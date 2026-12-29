"""Tier 0 chemoinformatics guardrails: RDKit validity, chemisorption exclusion, SA score, and Joback Tm/Tb."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from typing import Any

from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import Descriptors, QED, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

# Load RDKit's official Ertl & Schuffenhauer Synthetic Accessibility (SA) scorer when available.
_SAScorer = None
try:
    _sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
    if os.path.isdir(_sa_dir) and _sa_dir not in sys.path:
        sys.path.append(_sa_dir)
    import sascorer as _SAScorer  # type: ignore[import-not-found]
except Exception:  # noqa: BLE001
    _SAScorer = None


# Motifs known to undergo covalent chemisorption with CO2 (carbamate, carbonate, zwitterion)
# rather than reversible physical sorption.
CHEMISORPTION_SMARTS: dict[str, str] = {
    "unhindered_primary_aliphatic_amine": "[NX3;H2;!$(NC=O);!$(NS=O);!$(N[a]);!$(N-[C;X4](C)(C)C)]",
    "unhindered_secondary_aliphatic_amine": "[NX3;H1;!$(NC=O);!$(NS=O);!$(N[a]);!$(N([C;X4](C)(C)C)[C;X4](C)(C)C)]",
    "hydrazine_or_hydroxylamine": "[NX3;H2,H1][NX3,OX2]",
    "amidine_or_guanidine": "[NX3;!$(N=*)]C(=[NX2])[NX3,CX4,c]",
    "alkoxide_or_hydroxide": "[O-;X1]",
    "isocyanate_or_isothiocyanate": "[NX2]=C=[OX1,SX1]",
    "acyl_halide": "C(=O)[F,Cl,Br,I]",
    "anhydride": "C(=O)OC(=O)",
    "epoxide_or_aziridine": "[OX2,NX3]1[CX4][CX4]1",
    "strong_carbanion_or_ylide": "[C-]",
}

INSTABILITY_SMARTS: dict[str, str] = {
    "peroxide": "[OX2][OX2]",
    "azide": "[NX2]=[NX2+]=[NX1-]",
    "diazo": "[CX3]=[NX2+]=[NX1-]",
    "nitroso": "[NX2]=O",
    "trinitro_or_polynitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",  # counted (>2 rejected)
    "disulfide_reactive_thiol": "[SX2H1]",
    "michael_aldehyde": "[CX3H1](=O)[#6]",
    "ketene": "C=C=O",
    "carbodiimide": "[NX2]=C=[NX2]",
}

ALLOWED_ORGANIC_ELEMENTS: set[str] = {"C", "H", "O", "N", "S", "F", "P", "Si", "Cl", "Br"}

# Joback & Reid (1987) group-contribution increments: (SMARTS, dTb_K, dTm_K)
# Applied greedily from most specific to least specific to compute fast Tier 0 phase windows
# with explicit unassigned-atom extrapolation flags.
JOBACK_GROUPS: list[tuple[str, str, float, float]] = [
    ("ester_COO", "[CX3](=O)[OX2][#6]", 81.10, 53.60),
    ("carbonate_OCOO", "[OX2][CX3](=O)[OX2]", 103.50, 68.00),
    ("carboxylic_acid", "[CX3](=O)[OX2H1]", 169.09, 155.50),
    ("amide_CON", "[CX3](=O)[NX3]", 130.00, 95.00),
    ("sulfone_SO2", "[SX4](=O)(=O)", 145.00, 95.00),
    ("sulfoxide_SO", "[SX3](=O)", 120.00, 75.00),
    ("nitrile_CN", "[CX2]#[NX1]", 125.66, 59.89),
    ("nitro_NO2", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]", 152.54, 127.24),
    ("ketone_CO_ring", "[CX3;R](=O)", 94.97, 75.97),
    ("ketone_CO", "[CX3;!R](=O)", 76.75, 61.20),
    ("alcohol_OH_arom", "[OX2H1][a]", 76.34, 82.83),
    ("alcohol_OH", "[OX2H1][A]", 92.88, 44.45),
    ("ether_O_ring", "[OX2;R;!$(OC=O)]", 31.22, 23.05),
    ("ether_O", "[OX2;!R;!$(OC=O)]", 22.42, 22.23),
    ("thioether_S_ring", "[SX2;R]", 52.10, 79.93),
    ("thioether_S", "[SX2;!R]", 68.78, 34.40),
    ("tertiary_amine_N", "[NX3;H0;!R;!$(NC=O);!$(N=O)]", 11.74, 54.05),
    ("ring_N_arom", "[nX2]", 57.55, 68.40),
    ("ring_N_aliph", "[NX3;R;!$(NC=O)]", 45.00, 55.00),
    ("fluoro_F", "[FX1]", -0.03, -15.78),
    ("chloro_Cl", "[ClX1]", 38.13, 13.55),
    ("bromo_Br", "[BrX1]", 66.86, 43.43),
    ("arom_CH", "[cH1]", 26.73, 8.13),
    ("arom_C", "[cH0]", 31.01, 37.02),
    ("alkene_CH2", "[CX3;H2;!R]", 18.18, -4.32),
    ("alkene_CH", "[CX3;H1;!R]", 24.96, 8.73),
    ("alkene_C", "[CX3;H0;!R]", 24.14, 11.14),
    ("ring_CH2", "[CX4;H2;R]", 27.15, 7.75),
    ("ring_CH", "[CX4;H1;R]", 21.78, 19.88),
    ("ring_C", "[CX4;H0;R]", 21.32, 60.15),
    ("aliph_CH3", "[CX4;H3]", 23.58, -5.10),
    ("aliph_CH2", "[CX4;H2;!R]", 22.88, 11.27),
    ("aliph_CH", "[CX4;H1;!R]", 21.74, 12.64),
    ("aliph_C", "[CX4;H0;!R]", 18.25, 46.43),
]

_COMPILED_CHEMISORP = {k: Chem.MolFromSmarts(v) for k, v in CHEMISORPTION_SMARTS.items()}
_COMPILED_INSTAB = {k: Chem.MolFromSmarts(v) for k, v in INSTABILITY_SMARTS.items()}
_COMPILED_JOBACK = [(name, Chem.MolFromSmarts(s), dtb, dtm) for name, s, dtb, dtm in JOBACK_GROUPS]


@dataclass
class Tier0Result:
    smiles: str
    passed: bool
    canonical_smiles: str = ""
    inchikey: str = ""
    molecular_formula: str = ""
    molecular_weight: float = 0.0
    heavy_atom_count: int = 0
    rotatable_bonds: int = 0
    hbd: int = 0
    hba: int = 0
    tpsa: float = 0.0
    logp: float = 0.0
    sa_score: float = 10.0
    qed: float = 0.0
    fluorine_count: int = 0
    tm_k: float | None = None
    tb_k: float | None = None
    liquid_window_ok: bool | None = None
    phase_extrapolation_warning: bool = False
    phase_estimator_method: str = "joback_rdkit"
    rejection_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "smiles": self.smiles,
            "passed": self.passed,
            "canonical_smiles": self.canonical_smiles,
            "inchikey": self.inchikey,
            "molecular_formula": self.molecular_formula,
            "molecular_weight": round(self.molecular_weight, 3),
            "heavy_atom_count": self.heavy_atom_count,
            "rotatable_bonds": self.rotatable_bonds,
            "hbd": self.hbd,
            "hba": self.hba,
            "tpsa": round(self.tpsa, 2),
            "logp": round(self.logp, 3),
            "sa_score": round(self.sa_score, 3),
            "qed": round(self.qed, 3),
            "fluorine_count": self.fluorine_count,
            "tm_k": round(self.tm_k, 1) if self.tm_k is not None else None,
            "tb_k": round(self.tb_k, 1) if self.tb_k is not None else None,
            "liquid_window_ok": self.liquid_window_ok,
            "phase_extrapolation_warning": self.phase_extrapolation_warning,
            "phase_estimator_method": self.phase_estimator_method,
            "rejection_reasons": self.rejection_reasons,
            "warnings": self.warnings,
        }


def compute_sa_score(mol: Chem.Mol) -> float:
    """Compute Synthetic Accessibility score in [1.0 (easy), 10.0 (hard)]."""
    if _SAScorer is not None:
        try:
            return float(_SAScorer.calculateScore(mol))
        except Exception:  # noqa: BLE001
            pass

    # Deterministic complexity fallback if RDKit Contrib SA_Score is unavailable.
    n_atoms = max(mol.GetNumHeavyAtoms(), 1)
    n_chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    n_bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
    ring_info = mol.GetRingInfo()
    macrocycles = sum(1 for r in ring_info.AtomRings() if len(r) > 8)
    size_pen = math.pow(n_atoms, 1.005) - n_atoms
    stereo_pen = math.log10(n_chiral + 1)
    spiro_pen = math.log10(n_spiro + 1)
    bridge_pen = math.log10(n_bridge + 1)
    macro_pen = math.log10(2.0) if macrocycles > 0 else 0.0
    score = 1.8 + 0.45 * size_pen + 1.1 * stereo_pen + 1.5 * spiro_pen + 1.5 * bridge_pen + 1.2 * macro_pen
    return max(1.0, min(10.0, score))


def estimate_phase_properties(mol: Chem.Mol) -> tuple[float | None, float | None, bool, str]:
    """
    Estimate normal melting point (Tm, K) and boiling point (Tb, K) using Joback group contributions.
    Returns (tm_k, tb_k, extrapolation_warning, method_name).
    """
    # Prefer `thermo.joback.Joback` when installed inside the WSL2 conda environment.
    try:
        from thermo.joback import Joback  # type: ignore[import-not-found]

        jb = Joback(mol)
        if jb.counts:
            tb = jb.Tb(jb.counts)
            tm = jb.Tm(jb.counts)
            covered_atoms = sum(jb.counts.values())
            extrap = covered_atoms < max(1, int(0.7 * mol.GetNumHeavyAtoms()))
            return float(tm), float(tb), extrap, "joback_thermo"
    except Exception:  # noqa: BLE001
        pass

    # Built-in RDKit Joback & Reid (1987) group-contribution decomposition.
    assigned: set[int] = set()
    dtb_sum = 0.0
    dtm_sum = 0.0
    for _name, patt, dtb, dtm in _COMPILED_JOBACK:
        if patt is None:
            continue
        for match in mol.GetSubstructMatches(patt):
            if any(idx in assigned for idx in match):
                continue
            assigned.update(match)
            dtb_sum += dtb
            dtm_sum += dtm

    heavy = mol.GetNumHeavyAtoms()
    coverage = len(assigned) / max(heavy, 1)
    extrapolation_warning = coverage < 0.85 or heavy > 28
    if len(assigned) == 0:
        return None, None, True, "joback_rdkit_failed"

    tb_k = max(180.0, 198.2 + dtb_sum)
    tm_k = max(90.0, 122.5 + dtm_sum)
    # Joback Tm can occasionally exceed Tb for highly symmetric small rings; flag uncertainty.
    if tm_k >= tb_k - 10.0:
        extrapolation_warning = True
    return tm_k, tb_k, extrapolation_warning, "joback_rdkit"


def evaluate_tier0(
    smiles: str,
    regime: str = "liquid_solvent",
    operating_temp_k: float = 298.15,
    guardrails: dict[str, Any] | None = None,
) -> Tier0Result:
    """
    Run Tier 0 chemoinformatics validation, chemisorption exclusion, SA/stability screening,
    and liquid-window estimation on a candidate SMILES.
    """
    cfg = {
        "max_mw": 380.0,
        "min_mw": 30.0,
        "max_heavy_atoms": 26,
        "max_rotatable_bonds": 14,
        "max_sa_score": 4.5,
        "exclude_chemisorption": True,
        "enforce_stability": True,
        "enforce_liquid_window": True,
        "min_boiling_point_margin_k": 25.0,
        "allow_fluorine": True,
        "max_fluorine_atoms": 12,
        "blacklisted_smarts": [],
        **(guardrails or {}),
    }

    res = Tier0Result(smiles=smiles, passed=False)
    if not smiles or not isinstance(smiles, str):
        res.rejection_reasons.append("empty_or_invalid_smiles")
        return res

    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        res.rejection_reasons.append("rdkit_parse_failed")
        return res

    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:  # noqa: BLE001
        res.rejection_reasons.append(f"rdkit_sanitize_failed:{exc}")
        return res

    # Single neutral closed-shell organic molecule check
    frags = Chem.GetMolFrags(mol)
    if len(frags) > 1:
        res.rejection_reasons.append("multi_fragment_mixture_or_salt")

    if Chem.GetFormalCharge(mol) != 0:
        res.rejection_reasons.append(f"non_zero_formal_charge:{Chem.GetFormalCharge(mol)}")

    radical_electrons = sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())
    if radical_electrons > 0:
        res.rejection_reasons.append(f"open_shell_radical:{radical_electrons}")

    elements = {atom.GetSymbol() for atom in mol.GetAtoms()}
    disallowed = elements - ALLOWED_ORGANIC_ELEMENTS
    if disallowed:
        res.rejection_reasons.append(f"disallowed_elements:{','.join(sorted(disallowed))}")
    if "C" not in elements:
        res.rejection_reasons.append("non_organic_missing_carbon")

    res.canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
    res.inchikey = MolToInchiKey(mol)
    res.molecular_formula = rdMolDescriptors.CalcMolFormula(mol)
    res.molecular_weight = float(Descriptors.MolWt(mol))
    res.heavy_atom_count = int(mol.GetNumHeavyAtoms())
    res.rotatable_bonds = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    res.hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    res.hba = int(rdMolDescriptors.CalcNumHBA(mol))
    res.tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    res.logp = float(Descriptors.MolLogP(mol))
    res.sa_score = compute_sa_score(mol)
    res.qed = float(QED.qed(mol))
    res.fluorine_count = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "F")

    # Size & complexity bounds
    if res.molecular_weight < cfg["min_mw"] or res.molecular_weight > cfg["max_mw"]:
        res.rejection_reasons.append(
            f"mw_out_of_bounds:{res.molecular_weight:.1f} not in [{cfg['min_mw']},{cfg['max_mw']}]"
        )
    if res.heavy_atom_count > cfg["max_heavy_atoms"]:
        res.rejection_reasons.append(
            f"too_many_heavy_atoms:{res.heavy_atom_count}>{cfg['max_heavy_atoms']}"
        )
    if res.rotatable_bonds > cfg["max_rotatable_bonds"]:
        res.rejection_reasons.append(
            f"too_many_rotatable_bonds:{res.rotatable_bonds}>{cfg['max_rotatable_bonds']}"
        )
    if res.sa_score > cfg["max_sa_score"]:
        res.rejection_reasons.append(f"sa_score_too_high:{res.sa_score:.2f}>{cfg['max_sa_score']}")

    if not cfg["allow_fluorine"] and res.fluorine_count > 0:
        res.rejection_reasons.append("fluorine_disallowed_by_campaign")
    elif res.fluorine_count > cfg["max_fluorine_atoms"]:
        res.rejection_reasons.append(
            f"excessive_fluorination_pfas_risk:{res.fluorine_count}>{cfg['max_fluorine_atoms']}"
        )

    # Strictly physical capture: exclude chemisorption-prone functional groups
    if cfg["exclude_chemisorption"]:
        for name, patt in _COMPILED_CHEMISORP.items():
            if patt is not None and mol.HasSubstructMatch(patt):
                res.rejection_reasons.append(f"chemisorption_motif:{name}")

    # Chemical stability / reactivity filters
    if cfg["enforce_stability"]:
        for name, patt in _COMPILED_INSTAB.items():
            if patt is None:
                continue
            matches = mol.GetSubstructMatches(patt)
            if name == "trinitro_or_polynitro":
                if len(matches) > 2:
                    res.rejection_reasons.append(f"unstable_motif:{name}({len(matches)})")
            elif matches:
                res.rejection_reasons.append(f"unstable_motif:{name}")

    # Dynamic user-steered SMARTS blacklists
    for smarts in cfg.get("blacklisted_smarts", []):
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None and mol.HasSubstructMatch(patt):
            res.rejection_reasons.append(f"user_blacklisted_smarts:{smarts}")

    # Liquid-phase window estimation (Tm < T_op < Tb - margin)
    tm_k, tb_k, extrap_warn, method_name = estimate_phase_properties(mol)
    res.tm_k = tm_k
    res.tb_k = tb_k
    res.phase_extrapolation_warning = extrap_warn
    res.phase_estimator_method = method_name
    if extrap_warn:
        res.warnings.append(f"phase_estimator_extrapolation_uncertainty:{method_name}")

    if regime == "liquid_solvent" and tb_k is not None and tm_k is not None:
        margin = float(cfg["min_boiling_point_margin_k"])
        boiling_ok = tb_k >= (operating_temp_k + margin)
        melting_ok = tm_k <= (operating_temp_k + 15.0)  # +15 K tolerance for Joback Tm noise
        res.liquid_window_ok = boiling_ok and melting_ok
        if cfg["enforce_liquid_window"]:
            if not boiling_ok:
                res.rejection_reasons.append(
                    f"too_volatile_tb:{tb_k:.1f}K<{operating_temp_k + margin:.1f}K"
                )
            elif not melting_ok and not extrap_warn:
                res.rejection_reasons.append(
                    f"likely_solid_tm:{tm_k:.1f}K>{operating_temp_k + 15.0:.1f}K"
                )
            elif not melting_ok and extrap_warn:
                res.warnings.append(
                    f"uncertain_tm_above_operating_temp:{tm_k:.1f}K (flagged for COSMO-RS/MD check)"
                )

    res.passed = len(res.rejection_reasons) == 0
    return res
