"""Tier 1 semi-empirical physics: RDKit 3D embedding, GFN2-xTB optimization, CREST sampling, and retry ladder."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from backend.config import Settings, get_settings
from backend.simulation.runner import PhysicsToolMissingError, resolve_executable, run_physics_command
from backend.simulation.topology import (
    TopologyReport,
    XYZGeometry,
    parse_xtb_wbo,
    read_xyz_file,
    verify_host_guest_topology,
)

HARTREE_TO_KJ_MOL = 2625.4996394799

GUEST_SMILES_MAP: dict[str, str] = {
    "CO2": "O=C=O",
    "N2": "N#N",
    "CH4": "C",
    "H2": "[H][H]",
    "H2O": "O",
}


@dataclass
class XTBOptResult:
    converged: bool
    energy_hartree: float | None = None
    xyz_path: Path | None = None
    wbo_path: Path | None = None
    wall_seconds: float = 0.0
    retries_used: int = 0
    error_type: str | None = None
    error_detail: str | None = None


@dataclass
class XTBHostGuestResult:
    converged: bool
    host_smiles: str
    guest_name: str
    binding_energy_kj_mol: float | None = None
    chemisorbed: bool = False
    topology: TopologyReport | None = None
    best_complex_xyz: Path | None = None
    host_xyz: Path | None = None
    guest_xyz: Path | None = None
    n_host_atoms: int = 0
    n_poses_tried: int = 0
    n_poses_valid: int = 0
    wall_seconds: float = 0.0
    error_type: str | None = None
    error_detail: str | None = None
    diagnostics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "converged": self.converged,
            "host_smiles": self.host_smiles,
            "guest_name": self.guest_name,
            "binding_energy_kj_mol": round(self.binding_energy_kj_mol, 3)
            if self.binding_energy_kj_mol is not None
            else None,
            "chemisorbed": self.chemisorbed,
            "topology": self.topology.to_dict() if self.topology else None,
            "best_complex_xyz": str(self.best_complex_xyz) if self.best_complex_xyz else None,
            "host_xyz": str(self.host_xyz) if self.host_xyz else None,
            "guest_xyz": str(self.guest_xyz) if self.guest_xyz else None,
            "n_host_atoms": self.n_host_atoms,
            "n_poses_tried": self.n_poses_tried,
            "n_poses_valid": self.n_poses_valid,
            "wall_seconds": round(self.wall_seconds, 2),
            "error_type": self.error_type,
            "error_detail": self.error_detail,
            "diagnostics": self.diagnostics,
        }


def smiles_to_xyz_geometry(smiles: str, seed: int = 42) -> XYZGeometry:
    """Embed a SMILES into 3D coordinates using RDKit ETKDGv3 + MMFF94/UFF minimization."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    cid = AllChem.EmbedMolecule(mol, params)
    if cid < 0:
        cid = AllChem.EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True)
    if cid < 0:
        raise ValueError(f"RDKit 3D embedding failed for SMILES: {smiles}")

    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=500)
    except Exception:  # noqa: BLE001
        pass

    conf = mol.GetConformer(cid)
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())],
        dtype=float,
    )
    # Center geometry at centroid
    coords -= coords.mean(axis=0, keepdims=True)
    return XYZGeometry(symbols=symbols, coords=coords, comment=f"SMILES: {smiles}")


def _parse_xtb_energy(stdout: str, xyz_path: Path | None = None) -> float | None:
    m = re.search(r"TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh", stdout)
    if m:
        return float(m.group(1))
    if xyz_path and xyz_path.is_file():
        lines = xyz_path.read_text(encoding="utf-8").splitlines()
        if len(lines) >= 2:
            m2 = re.search(r"energy:\s*(-?\d+\.\d+)", lines[1])
            if m2:
                return float(m2.group(1))
    return None


def run_xtb_optimize(
    geom: XYZGeometry,
    work_dir: Path,
    settings: Settings | None = None,
    cores: int | None = None,
    opt_level: str = "normal",
    solvation: str | None = None,
) -> XTBOptResult:
    """Optimize an XYZ geometry with GFN2-xTB using a 3-step SCF convergence retry ladder."""
    cfg = settings or get_settings()
    xtb_exe = resolve_executable(cfg.xtb_bin)
    if not xtb_exe:
        raise PhysicsToolMissingError(
            f"xTB binary '{cfg.xtb_bin}' not found. Run inside the WSL2 'co2-capture' conda environment."
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    in_xyz = work_dir / "input.xyz"
    in_xyz.write_text(geom.to_xyz_string(), encoding="utf-8")

    n_cores = cores or cfg.tier1_cores_per_job
    retry_ladder: list[list[str]] = [
        ["--gfn", "2", "--opt", opt_level, "--iterations", "300"],
        ["--gfn", "2", "--opt", opt_level, "--etemp", "600", "--iterations", "500"],
        ["--gfn", "2", "--opt", "loose", "--etemp", "1000", "--acc", "2.0", "--iterations", "600"],
    ]

    total_wall = 0.0
    last_err = ""
    for attempt, flags in enumerate(retry_ladder):
        args = [xtb_exe, "input.xyz", *flags, "-P", str(n_cores)]
        if solvation:
            args.extend(["--alpb", solvation])

        cmd_res = run_physics_command(args, cwd=work_dir, timeout_s=cfg.tier1_timeout_s, cores=n_cores)
        total_wall += cmd_res.wall_seconds
        (work_dir / f"xtb_attempt_{attempt}.log").write_text(
            cmd_res.stdout + "\n--- STDERR ---\n" + cmd_res.stderr,
            encoding="utf-8",
        )
        opt_xyz = work_dir / "xtbopt.xyz"
        if cmd_res.returncode == 0 and opt_xyz.is_file():
            energy = _parse_xtb_energy(cmd_res.stdout, opt_xyz)
            if energy is not None:
                return XTBOptResult(
                    converged=True,
                    energy_hartree=energy,
                    xyz_path=opt_xyz,
                    wbo_path=work_dir / "wbo" if (work_dir / "wbo").is_file() else None,
                    wall_seconds=total_wall,
                    retries_used=attempt,
                )
        if cmd_res.timed_out:
            return XTBOptResult(
                converged=False,
                wall_seconds=total_wall,
                retries_used=attempt,
                error_type="timeout",
                error_detail=f"xTB timed out after {cfg.tier1_timeout_s}s",
            )
        last_err = (cmd_res.stderr or cmd_res.stdout)[-500:]

    return XTBOptResult(
        converged=False,
        wall_seconds=total_wall,
        retries_used=len(retry_ladder) - 1,
        error_type="scf_or_opt_failed",
        error_detail=last_err,
    )


def _split_multixyz(path: Path, max_conformers: int) -> list[Path]:
    """Split a multi-frame CREST XYZ ensemble into individual conformer files."""
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    out_paths: list[Path] = []
    idx = 0
    conf_num = 0
    while idx < len(lines) and conf_num < max_conformers:
        if not lines[idx].strip():
            idx += 1
            continue
        n_atoms = int(lines[idx].strip())
        block = lines[idx : idx + n_atoms + 2]
        if len(block) < n_atoms + 2:
            break
        out = path.parent / f"conformer_{conf_num:02d}.xyz"
        out.write_text("\n".join(block) + "\n", encoding="utf-8")
        out_paths.append(out)
        idx += n_atoms + 2
        conf_num += 1
    return out_paths


def run_xtb_conformer_ensemble(
    smiles: str,
    work_dir: Path,
    settings: Settings | None = None,
    cores: int | None = None,
    use_crest: bool = True,
    ewin_kcal: float = 4.0,
    max_conformers: int = 3,
) -> dict[str, Any]:
    """
    Generate an optimized conformer ensemble for an isolated molecule (used by Liquid Solvent Tier 1 -> 2A).
    Runs GFN2-xTB optimization followed by CREST conformer sampling when enabled and available.
    """
    cfg = settings or get_settings()
    n_cores = cores or cfg.tier1_cores_per_job
    geom = smiles_to_xyz_geometry(smiles)
    opt_dir = work_dir / "monomer_opt"
    opt = run_xtb_optimize(geom, opt_dir, settings=cfg, cores=n_cores, opt_level="tight")
    if not opt.converged or opt.xyz_path is None:
        return {
            "converged": False,
            "error_type": opt.error_type,
            "error_detail": opt.error_detail,
            "wall_seconds": opt.wall_seconds,
            "conformer_xyz_paths": [],
        }

    conformer_paths = [opt.xyz_path]
    total_wall = opt.wall_seconds
    crest_exe = resolve_executable(cfg.crest_bin)
    crest_used = False

    if use_crest and crest_exe and geom.n_atoms >= 6:
        crest_dir = work_dir / "crest"
        crest_dir.mkdir(parents=True, exist_ok=True)
        seed_xyz = crest_dir / "seed.xyz"
        seed_xyz.write_text(opt.xyz_path.read_text(encoding="utf-8"), encoding="utf-8")
        cmd_res = run_physics_command(
            [crest_exe, "seed.xyz", "--gfn2", "--ewin", str(ewin_kcal), "-T", str(n_cores), "--quick"],
            cwd=crest_dir,
            timeout_s=cfg.tier1_timeout_s,
            cores=n_cores,
        )
        total_wall += cmd_res.wall_seconds
        (crest_dir / "crest.log").write_text(cmd_res.stdout + "\n" + cmd_res.stderr, encoding="utf-8")
        ens = crest_dir / "crest_conformers.xyz"
        if cmd_res.returncode == 0 and ens.is_file():
            split = _split_multixyz(ens, max_conformers=max_conformers)
            if split:
                conformer_paths = split
                crest_used = True

    return {
        "converged": True,
        "monomer_energy_hartree": opt.energy_hartree,
        "monomer_xyz": str(conformer_paths[0]),
        "conformer_xyz_paths": [str(p) for p in conformer_paths],
        "n_conformers": len(conformer_paths),
        "crest_used": crest_used,
        "wall_seconds": round(total_wall, 2),
        "retries_used": opt.retries_used,
    }


def _generate_host_guest_poses(
    host: XYZGeometry,
    guest: XYZGeometry,
    max_poses: int = 6,
) -> list[XYZGeometry]:
    """
    Place guest molecule near Lewis-basic polar heteroatoms (O, N, S, F) and molecular faces
    at ~3.2 A non-overlapping separation to sample physically meaningful physisorption sites.
    """
    poses: list[XYZGeometry] = []
    centroid = host.coords.mean(axis=0)

    # Candidate anchor atoms: polar heteroatoms first, then fallback radial directions
    polar_indices = [i for i, sym in enumerate(host.symbols) if sym in {"O", "N", "S", "F"}]
    directions: list[tuple[np.ndarray, np.ndarray]] = []
    for idx in polar_indices:
        anchor = host.coords[idx]
        vec = anchor - centroid
        norm = float(np.linalg.norm(vec))
        unit = vec / norm if norm > 0.2 else np.array([0.0, 0.0, 1.0])
        directions.append((anchor, unit))

    # Add orthogonal face approaches around centroid (important for pi-stacking / quadrupole interactions)
    for axis in (
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, -1.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    ):
        directions.append((centroid, axis))

    seen_centers: list[np.ndarray] = []
    for anchor, unit in directions:
        if len(poses) >= max_poses:
            break
        # Push guest outward along unit vector until min host-guest atom distance >= 2.9 A
        placed: np.ndarray | None = None
        for dist in (3.0, 3.4, 3.8, 4.3, 4.8):
            shift = anchor + unit * dist
            g_coords = guest.coords + shift
            diff = host.coords[:, None, :] - g_coords[None, :, :]
            min_d = float(np.min(np.linalg.norm(diff, axis=-1)))
            if min_d >= 2.85:
                placed = g_coords
                break
        if placed is None:
            continue
        g_center = placed.mean(axis=0)
        if any(float(np.linalg.norm(g_center - prev)) < 1.2 for prev in seen_centers):
            continue
        seen_centers.append(g_center)
        poses.append(
            XYZGeometry(
                symbols=host.symbols + guest.symbols,
                coords=np.vstack([host.coords, placed]),
                comment=f"pose_{len(poses)}",
            )
        )

    return poses


def run_xtb_host_guest(
    host_smiles: str,
    guest_smiles: str,
    work_dir: Path,
    guest_name: str = "CO2",
    settings: Settings | None = None,
    cores: int | None = None,
    max_poses: int = 5,
    use_crest: bool = False,
) -> XTBHostGuestResult:
    """
    Evaluate non-covalent Host...Guest binding energy with GFN2-xTB across sampled binding poses,
    performing automated pre/post-optimization topology verification to reject chemisorption.
    """
    cfg = settings or get_settings()
    n_cores = cores or cfg.tier1_cores_per_job
    work_dir.mkdir(parents=True, exist_ok=True)

    res = XTBHostGuestResult(converged=False, host_smiles=host_smiles, guest_name=guest_name)

    host_init = smiles_to_xyz_geometry(host_smiles, seed=42)
    guest_init = smiles_to_xyz_geometry(guest_smiles, seed=7)
    res.n_host_atoms = host_init.n_atoms

    # 1. Optimize isolated host & guest monomers
    host_opt = run_xtb_optimize(host_init, work_dir / "host", settings=cfg, cores=n_cores, opt_level="tight")
    guest_opt = run_xtb_optimize(guest_init, work_dir / "guest", settings=cfg, cores=n_cores, opt_level="tight")
    res.wall_seconds += host_opt.wall_seconds + guest_opt.wall_seconds

    if not host_opt.converged or host_opt.energy_hartree is None or host_opt.xyz_path is None:
        res.error_type = host_opt.error_type or "host_opt_failed"
        res.error_detail = host_opt.error_detail
        return res
    if not guest_opt.converged or guest_opt.energy_hartree is None or guest_opt.xyz_path is None:
        res.error_type = guest_opt.error_type or "guest_opt_failed"
        res.error_detail = guest_opt.error_detail
        return res

    res.host_xyz = host_opt.xyz_path
    res.guest_xyz = guest_opt.xyz_path
    host_geom = read_xyz_file(host_opt.xyz_path)
    guest_geom = read_xyz_file(guest_opt.xyz_path)

    # 2. Sample & optimize multiple non-covalent complex poses
    poses = _generate_host_guest_poses(host_geom, guest_geom, max_poses=max_poses)
    res.n_poses_tried = len(poses)

    best_e_bind: float | None = None
    best_xyz: Path | None = None
    best_topo: TopologyReport | None = None
    any_chemisorbed = False

    for idx, pose in enumerate(poses):
        pose_dir = work_dir / f"pose_{idx:02d}"
        pose_opt = run_xtb_optimize(pose, pose_dir, settings=cfg, cores=n_cores, opt_level="normal")
        res.wall_seconds += pose_opt.wall_seconds
        if not pose_opt.converged or pose_opt.energy_hartree is None or pose_opt.xyz_path is None:
            res.diagnostics.append(f"pose_{idx}:opt_failed({pose_opt.error_type})")
            continue

        post_geom = read_xyz_file(pose_opt.xyz_path)
        wbo = parse_xtb_wbo(pose_opt.wbo_path) if pose_opt.wbo_path else None
        topo = verify_host_guest_topology(
            pre_geom=pose,
            post_geom=post_geom,
            n_host_atoms=host_geom.n_atoms,
            guest_name=guest_name,
            wbo_map=wbo,
        )
        if topo.chemisorbed:
            any_chemisorbed = True
            res.diagnostics.append(f"pose_{idx}:chemisorbed({';'.join(topo.reasons)})")
            continue
        if not topo.passed:
            res.diagnostics.append(f"pose_{idx}:topology_failed({';'.join(topo.reasons)})")
            continue

        e_bind = (pose_opt.energy_hartree - host_opt.energy_hartree - guest_opt.energy_hartree) * HARTREE_TO_KJ_MOL
        res.n_poses_valid += 1
        if best_e_bind is None or e_bind < best_e_bind:
            best_e_bind = e_bind
            best_xyz = pose_opt.xyz_path
            best_topo = topo

    if best_e_bind is not None and best_xyz is not None:
        final_xyz = work_dir / f"best_complex_{guest_name.lower()}.xyz"
        final_xyz.write_text(best_xyz.read_text(encoding="utf-8"), encoding="utf-8")
        res.converged = True
        res.binding_energy_kj_mol = best_e_bind
        res.best_complex_xyz = final_xyz
        res.topology = best_topo
        res.chemisorbed = False
        return res

    res.chemisorbed = any_chemisorbed
    if any_chemisorbed:
        res.error_type = "unintended_chemisorption"
        res.error_detail = f"All converging {guest_name} poses formed covalent adducts or activated {guest_name}."
    else:
        res.error_type = "no_valid_physisorption_pose"
        res.error_detail = "; ".join(res.diagnostics[-4:])
    return res
