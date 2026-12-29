"""Regime 1: Gas-phase / supramolecular host-guest CO2 binding with BSSE DFT and SAPT0 decomposition."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from backend.config import Settings, get_settings
from backend.regimes.base import CaptureRegime, GuardrailConfig, MethodConfig, OperatingConditions
from backend.simulation.orca_dft import run_orca_bsse_binding
from backend.simulation.psi4_sapt import run_psi4_sapt0
from backend.simulation.xtb_crest import GUEST_SMILES_MAP, run_xtb_host_guest


def _sweet_spot_score(delta_h_kj_mol: float, low: float, ideal: float, high: float) -> float:
    """
    Smoothly score a binding enthalpy (negative = exothermic) in [0, 1],
    peaking at `ideal` and penalizing both under-binding (> high) and over-binding / chemisorption (< low).
    """
    if low <= delta_h_kj_mol <= high:
        half_width = max(abs(high - ideal), abs(ideal - low), 4.0)
        return float(math.exp(-0.5 * ((delta_h_kj_mol - ideal) / (0.85 * half_width)) ** 2))
    dist = (delta_h_kj_mol - high) if delta_h_kj_mol > high else (low - delta_h_kj_mol)
    return float(max(0.0, 0.35 * math.exp(-dist / 10.0)))


class HostGuestRegime(CaptureRegime):
    """Non-covalent small-molecule host...CO2 binding, selectivity, and SAPT0 energy decomposition."""

    name = "host_guest"
    display_name = "Host–Guest Molecular Binding (DFT BSSE + SAPT0)"
    objective_names = [
        "affinity_sweet_spot",
        "selectivity_delta_e",
        "synthesizability",
    ]

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def evaluate_tier1(
        self,
        smiles: str,
        inchikey: str,
        work_dir: Path,
        conditions: OperatingConditions,
        methods: MethodConfig,
    ) -> dict[str, Any]:
        work_dir.mkdir(parents=True, exist_ok=True)
        co2_res = run_xtb_host_guest(
            host_smiles=smiles,
            guest_smiles=GUEST_SMILES_MAP["CO2"],
            work_dir=work_dir / "co2",
            guest_name="CO2",
            settings=self.settings,
            max_poses=5,
            use_crest=methods.use_crest,
        )
        if not co2_res.converged:
            return {
                "converged": False,
                "chemisorbed": co2_res.chemisorbed,
                "error_type": co2_res.error_type,
                "error_detail": co2_res.error_detail,
                "co2": co2_res.to_dict(),
                "wall_seconds": co2_res.wall_seconds,
            }

        comp_name = conditions.primary_competitor.upper()
        comp_smiles = GUEST_SMILES_MAP.get(comp_name, GUEST_SMILES_MAP["N2"])
        comp_res = run_xtb_host_guest(
            host_smiles=smiles,
            guest_smiles=comp_smiles,
            work_dir=work_dir / comp_name.lower(),
            guest_name=comp_name,
            settings=self.settings,
            max_poses=4,
            use_crest=False,
        )

        # Positive selectivity_delta_e_kj means host binds CO2 more strongly (more negative) than competitor
        sel_delta_e = None
        if co2_res.binding_energy_kj_mol is not None and comp_res.binding_energy_kj_mol is not None:
            sel_delta_e = comp_res.binding_energy_kj_mol - co2_res.binding_energy_kj_mol

        return {
            "converged": True,
            "chemisorbed": False,
            "delta_e_co2_xtb_kj_mol": co2_res.binding_energy_kj_mol,
            "delta_e_comp_xtb_kj_mol": comp_res.binding_energy_kj_mol,
            "competitor": comp_name,
            "selectivity_delta_e_xtb_kj_mol": round(sel_delta_e, 3) if sel_delta_e is not None else None,
            "best_co2_complex_xyz": str(co2_res.best_complex_xyz) if co2_res.best_complex_xyz else None,
            "best_comp_complex_xyz": str(comp_res.best_complex_xyz) if comp_res.best_complex_xyz else None,
            "n_host_atoms": co2_res.n_host_atoms,
            "co2": co2_res.to_dict(),
            "competitor_result": comp_res.to_dict(),
            "wall_seconds": round(co2_res.wall_seconds + comp_res.wall_seconds, 2),
        }

    def evaluate_tier2a(
        self,
        smiles: str,
        inchikey: str,
        work_dir: Path,
        conditions: OperatingConditions,
        methods: MethodConfig,
        tier1_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        work_dir.mkdir(parents=True, exist_ok=True)
        if not tier1_data or not tier1_data.get("best_co2_complex_xyz"):
            tier1_data = self.evaluate_tier1(smiles, inchikey, work_dir / "tier1_seed", conditions, methods)
            if not tier1_data.get("converged"):
                return {
                    "converged": False,
                    "chemisorbed": tier1_data.get("chemisorbed", False),
                    "error_type": tier1_data.get("error_type", "tier1_seed_failed"),
                    "error_detail": tier1_data.get("error_detail"),
                }

        co2_xyz = Path(tier1_data["best_co2_complex_xyz"])
        n_host = int(tier1_data["n_host_atoms"])
        comp_name = conditions.primary_competitor.upper()

        # 1. ORCA 6 BSSE-corrected DFT binding for CO2
        dft_co2 = run_orca_bsse_binding(
            complex_xyz_path=co2_xyz,
            n_host_atoms=n_host,
            work_dir=work_dir / "orca_co2",
            guest_name="CO2",
            method=methods.orca_binding_method,
            settings=self.settings,
        )
        if not dft_co2.converged or dft_co2.optimized_complex_xyz is None:
            return {
                "converged": False,
                "chemisorbed": dft_co2.chemisorbed,
                "error_type": dft_co2.error_type,
                "error_detail": dft_co2.error_detail,
                "dft_co2": dft_co2.to_dict(),
                "wall_seconds": dft_co2.wall_seconds,
            }

        # 2. ORCA 6 BSSE-corrected DFT binding for primary competitor (if pose available)
        dft_comp_dict: dict[str, Any] | None = None
        sel_delta_e_dft: float | None = None
        wall_total = dft_co2.wall_seconds
        if tier1_data.get("best_comp_complex_xyz"):
            dft_comp = run_orca_bsse_binding(
                complex_xyz_path=Path(tier1_data["best_comp_complex_xyz"]),
                n_host_atoms=n_host,
                work_dir=work_dir / f"orca_{comp_name.lower()}",
                guest_name=comp_name,
                method=methods.orca_binding_method,
                settings=self.settings,
            )
            wall_total += dft_comp.wall_seconds
            dft_comp_dict = dft_comp.to_dict()
            if dft_comp.converged and dft_comp.delta_e_bsse_kj_mol is not None and dft_co2.delta_e_bsse_kj_mol is not None:
                sel_delta_e_dft = dft_comp.delta_e_bsse_kj_mol - dft_co2.delta_e_bsse_kj_mol

        # 3. Psi4 SAPT0 energy decomposition on the DFT-optimized Host...CO2 complex
        sapt_res = run_psi4_sapt0(
            complex_xyz_path=dft_co2.optimized_complex_xyz,
            n_host_atoms=n_host,
            work_dir=work_dir / "psi4_sapt0",
            method=methods.psi4_sapt_method,
            settings=self.settings,
        )
        wall_total += sapt_res.wall_seconds

        return {
            "converged": True,
            "chemisorbed": False,
            "delta_e_co2_bsse_kj_mol": dft_co2.delta_e_bsse_kj_mol,
            "delta_e_comp_bsse_kj_mol": dft_comp_dict.get("delta_e_bsse_kj_mol") if dft_comp_dict else None,
            "competitor": comp_name,
            "selectivity_delta_e_dft_kj_mol": round(sel_delta_e_dft, 3) if sel_delta_e_dft is not None else None,
            "optimized_complex_xyz": str(dft_co2.optimized_complex_xyz),
            "n_host_atoms": n_host,
            "dft_co2": dft_co2.to_dict(),
            "dft_competitor": dft_comp_dict,
            "sapt0": sapt_res.to_dict(),
            "wall_seconds": round(wall_total, 2),
        }

    def evaluate_tier2b(
        self,
        smiles: str,
        inchikey: str,
        work_dir: Path,
        conditions: OperatingConditions,
        methods: MethodConfig,
    ) -> dict[str, Any]:
        # Host-guest regime can optionally run condensed-phase OpenMM liquid check as well
        from backend.simulation.openmm_md import run_openmm_liquid_md

        return run_openmm_liquid_md(smiles, work_dir, conditions, methods, settings=self.settings)

    def extract_objectives(
        self,
        properties: dict[str, Any],
        conditions: OperatingConditions,
        guardrails: GuardrailConfig,
    ) -> dict[str, float]:
        t0 = properties.get("tier0", {})
        t1 = properties.get("tier1", {})
        t2 = properties.get("tier2a", {})

        # Prefer Tier 2A BSSE DFT over Tier 1 xTB when available
        delta_e = t2.get("delta_e_co2_bsse_kj_mol")
        if delta_e is None:
            delta_e = t1.get("delta_e_co2_xtb_kj_mol")

        sel = t2.get("selectivity_delta_e_dft_kj_mol")
        if sel is None:
            sel = t1.get("selectivity_delta_e_xtb_kj_mol")

        ss = guardrails.sweet_spot
        affinity_score = (
            _sweet_spot_score(float(delta_e), ss.delta_h_min_kj_mol, ss.delta_h_ideal_kj_mol, ss.delta_h_max_kj_mol)
            if delta_e is not None
            else 0.0
        )
        # Normalize selectivity delta E (kJ/mol) cleanly to [0, 1] where >= 25 kJ/mol saturates near 1
        sel_score = max(0.0, min(1.0, (float(sel) + 5.0) / 30.0)) if sel is not None else 0.0
        sa = float(t0.get("sa_score", 5.0))
        sa_score_norm = max(0.0, min(1.0, (10.0 - sa) / 9.0))

        return {
            "affinity_sweet_spot": round(affinity_score, 4),
            "selectivity_delta_e": round(sel_score, 4),
            "synthesizability": round(sa_score_norm, 4),
        }
