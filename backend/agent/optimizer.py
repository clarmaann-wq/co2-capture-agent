"""Multi-objective Pareto front ranking, deterministic hypervolume, and surrogate/Bayesian acquisition."""

from __future__ import annotations

from typing import Any

import numpy as np


def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """Return True if objective vector `a` Pareto-dominates `b` (all objectives maximized)."""
    return bool(np.all(a >= b - 1e-12) and np.any(a > b + 1e-12))


def compute_pareto_ranks(
    items: list[dict[str, Any]],
    objective_names: list[str],
) -> dict[str, tuple[int, bool, float]]:
    """
    Fast non-dominated sorting across all evaluated molecules.
    Returns mapping: molecule_id -> (pareto_rank [1-indexed], dominated_bool, composite_score).
    """
    valid: list[tuple[str, np.ndarray]] = []
    for item in items:
        objs = item.get("objectives")
        if not objs:
            continue
        vec = np.array([float(objs.get(k, 0.0)) for k in objective_names], dtype=float)
        valid.append((item["id"], vec))

    if not valid:
        return {}

    n = len(valid)
    ids = [v[0] for v in valid]
    mat = np.vstack([v[1] for v in valid])

    # Standard NSGA-II non-dominated sorting
    dom_sets: list[list[int]] = [[] for _ in range(n)]
    dom_counts = np.zeros(n, dtype=int)
    fronts: list[list[int]] = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if _dominates(mat[i], mat[j]):
                dom_sets[i].append(j)
            elif _dominates(mat[j], mat[i]):
                dom_counts[i] += 1
        if dom_counts[i] == 0:
            fronts[0].append(i)

    rank_map: dict[int, int] = {}
    curr = 0
    while curr < len(fronts) and fronts[curr]:
        next_front: list[int] = []
        for idx in fronts[curr]:
            rank_map[idx] = curr + 1
            for q in dom_sets[idx]:
                dom_counts[q] -= 1
                if dom_counts[q] == 0:
                    next_front.append(q)
        curr += 1
        if next_front:
            fronts.append(next_front)

    out: dict[str, tuple[int, bool, float]] = {}
    for i, mid in enumerate(ids):
        rank = rank_map.get(i, len(fronts) + 1)
        dominated = rank > 1
        # Balanced geometric/arithmetic composite score in [0, 1] for tie-breaking & surrogate training
        mean_val = float(np.mean(mat[i]))
        min_val = float(np.min(mat[i]))
        composite = round(0.75 * mean_val + 0.25 * min_val, 5)
        out[mid] = (rank, dominated, composite)

    return out


def compute_hypervolume(
    pareto_points: list[list[float]],
    ref_point: list[float] | None = None,
    n_samples: int = 20000,
    seed: int = 2026,
) -> float:
    """
    Compute deterministic Pareto hypervolume in [0, 1]^d relative to `ref_point` (default origin 0^d).
    Exact for 1D/2D; deterministic fixed-seed Monte Carlo for >=3D objectives.
    """
    if not pareto_points:
        return 0.0
    pts = np.asarray(pareto_points, dtype=float)
    d = pts.shape[1]
    ref = np.zeros(d, dtype=float) if ref_point is None else np.asarray(ref_point, dtype=float)
    pts = np.clip(pts, ref, 1.0)

    if d == 1:
        return float(np.max(pts[:, 0]) - ref[0])
    if d == 2:
        order = np.argsort(-pts[:, 0])
        sorted_pts = pts[order]
        hv = 0.0
        max_y = ref[1]
        for x, y in sorted_pts:
            if y > max_y:
                hv += (x - ref[0]) * (y - max_y)
                max_y = y
        return round(float(hv), 6)

    rng = np.random.default_rng(seed)
    samples = rng.uniform(ref, 1.0, size=(n_samples, d))
    # A sample point s is dominated by the front iff exists p in pts with p >= s elementwise
    dominated = np.zeros(n_samples, dtype=bool)
    for p in pts:
        dominated |= np.all(p >= samples, axis=1)
    box_vol = float(np.prod(1.0 - ref))
    return round(float(np.mean(dominated)) * box_vol, 6)


def featurize_molecule(smiles: str, tier1_metrics: dict[str, Any] | None = None) -> tuple[np.ndarray, Any]:
    """Build combined Morgan fingerprint + physicochemical + Tier 1 physics feature vector."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(266, dtype=float), None

    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=256)
    arr = np.zeros(256, dtype=float)
    DataStructs.ConvertToNumpyArray(fp, arr)

    t1 = tier1_metrics or {}
    phys = np.array(
        [
            Descriptors.MolWt(mol) / 400.0,
            rdMolDescriptors.CalcTPSA(mol) / 150.0,
            Descriptors.MolLogP(mol) / 5.0,
            rdMolDescriptors.CalcNumHBA(mol) / 10.0,
            rdMolDescriptors.CalcNumHBD(mol) / 5.0,
            rdMolDescriptors.CalcNumRotatableBonds(mol) / 15.0,
            sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "F") / 12.0,
            float(t1.get("delta_e_co2_xtb_kj_mol") or 0.0) / 40.0,
            float(t1.get("selectivity_delta_e_xtb_kj_mol") or 0.0) / 25.0,
            1.0 if t1.get("converged") else 0.0,
        ],
        dtype=float,
    )
    return np.concatenate([arr, phys]), fp


def select_tier2_candidates(
    tier1_pool: list[dict[str, Any]],
    tier2_history: list[dict[str, Any]],
    k: int = 3,
    kappa: float = 1.25,
) -> list[tuple[dict[str, Any], float]]:
    """
    Select top `k` Tier 1 survivors for expensive Tier 2A (ORCA/COSMO-RS/SAPT0) evaluation using:
      - Random-Forest ensemble UCB acquisition (`mu + kappa * sigma`) trained on Tier 2A history
        once >= 4 Tier 2A observations exist, OR
      - Tier 1 multi-objective score in early iterations,
      paired with greedy Tanimoto diversity weighting so each batch explores complementary scaffolds.
    """
    if not tier1_pool or k <= 0:
        return []

    pool_feats: list[np.ndarray] = []
    pool_fps: list[Any] = []
    for mol in tier1_pool:
        x, fp = featurize_molecule(mol["canonical_smiles"], mol.get("properties", {}).get("tier1"))
        pool_feats.append(x)
        pool_fps.append(fp)
    X_pool = np.vstack(pool_feats)

    # Train ensemble surrogate if enough real Tier 2A measurements exist
    train_x: list[np.ndarray] = []
    train_y: list[float] = []
    for mol in tier2_history:
        if mol.get("composite_score") is not None:
            x, _ = featurize_molecule(mol["canonical_smiles"], mol.get("properties", {}).get("tier1"))
            train_x.append(x)
            train_y.append(float(mol["composite_score"]))

    if len(train_y) >= 4:
        from sklearn.ensemble import RandomForestRegressor

        rf = RandomForestRegressor(n_estimators=64, random_state=42, min_samples_leaf=1)
        rf.fit(np.vstack(train_x), np.asarray(train_y, dtype=float))
        tree_preds = np.vstack([est.predict(X_pool) for est in rf.estimators_])
        mu = np.mean(tree_preds, axis=0)
        sigma = np.std(tree_preds, axis=0)
        # Blend surrogate UCB with current Tier 1 score so strong xTB hits aren't missed
        t1_scores = np.array([float(m.get("composite_score") or 0.0) for m in tier1_pool], dtype=float)
        base_acq = 0.65 * (mu + kappa * sigma) + 0.35 * t1_scores
    else:
        base_acq = np.array([float(m.get("composite_score") or 0.0) for m in tier1_pool], dtype=float)

    # Greedy diversity-aware selection (penalize near-duplicate Tanimoto similarity > 0.75 within batch)
    selected: list[tuple[dict[str, Any], float]] = []
    selected_indices: list[int] = []
    remaining = set(range(len(tier1_pool)))

    while remaining and len(selected) < k:
        from rdkit import DataStructs

        best_idx = -1
        best_val = -1e9
        for idx in remaining:
            val = float(base_acq[idx])
            if selected_indices and pool_fps[idx] is not None:
                max_sim = max(
                    DataStructs.TanimotoSimilarity(pool_fps[idx], pool_fps[s_idx])
                    for s_idx in selected_indices
                    if pool_fps[s_idx] is not None
                )
                if max_sim > 0.75:
                    val -= 0.25 * (max_sim - 0.75)
            if val > best_val:
                best_val = val
                best_idx = idx

        remaining.remove(best_idx)
        selected_indices.append(best_idx)
        selected.append((tier1_pool[best_idx], round(best_val, 5)))

    return selected
