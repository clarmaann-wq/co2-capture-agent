"""Regime 2: Liquid physical CO2 solvents (CREST + ORCA .orcacosmo + openCOSMO-RS + optional SAPT0/OpenMM)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import Descriptors

from backend.config import Settings, get_settings
from backend.regimes.base import CaptureRegime, GuardrailConfig, MethodConfig, OperatingConditions
from backend.regimes.host_guest import _sweet_spot_score
from backend.simulation.cosmo_rs import run_cosmo_rs_solvent_analysis
from backend.simulation.openmm_md import run_openmm_liquid_md
from backend.simulation.orca_dft import run_orca_cosmo_profile
from backend.simulation.psi4_sapt import run_psi4_sapt0
from backend.simulation.xtb_crest import GUEST_SMILES_MAP, run_xtb_conformer_ensemble, run_xtb_host_guest


class LiquidSolventRegime(CaptureRegime):
    """
    Publication-grade physical solvent discovery:
      - Tier 1: GFN2-xTB/CREST conformers + fast 1:1 CO2 & competitor interaction screening
      - Tier 2A: ORCA 6 calibrated `.orcacosmo` -> openCOSMO-RS Henry's law solubility, selectivity,
                 Delta H_abs, P_vap(T), and PSA/TSA working capacity (+ optional Psi4 SAPT0)
      - Tier 2B: On-demand OpenMM + OpenFF + Packmol NPT MD liquid density validation
    """

    name = "liquid_solvent"
    display_name = "Liquid Physical Solvents (ORCA + openCOSMO-RS + OpenMM)"
    objective_names = [
        "working_capacity",
        "selectivity",
        "regen_sweet_spot",
        "low_volatility",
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

        # 1. Conformer ensemble of isolated solvent (feeds Tier 2A ORCA .orcacosmo directly)
        conf_res = run_xtb_conformer_ensemble(
            smiles=smiles,
            work_dir=work_dir / "conformers",
            settings=self.settings,
            use_crest=methods.use_crest,
            ewin_kcal=methods.crest_ewin_kcal,
            max_conformers=methods.max_conformers_cosmo,
        )
        if not conf_res.get("converged"):
            return {
                "converged": False,
                "chemisorbed": False,
                "error_type": conf_res.get("error_type", "conformer_opt_failed"),
                "error_detail": conf_res.get("error_detail"),
                "wall_seconds": conf_res.get("wall_seconds", 0.0),
            }

        # 2. Fast 1:1 Host...CO2 & primary-competitor GFN2-xTB interaction proxy + chemisorption guard
        co2_res = run_xtb_host_guest(
            host_smiles=smiles,
            guest_smiles=GUEST_SMILES_MAP["CO2"],
            work_dir=work_dir / "co2_cluster",
            guest_name="CO2",
            settings=self.settings,
            max_poses=4,
            use_crest=False,
        )
        if not co2_res.converged:
            return {
                "converged": False,
                "chemisorbed": co2_res.chemisorbed,
                "error_type": co2_res.error_type,
                "error_detail": co2_res.error_detail,
                "conformers": conf_res,
                "co2": co2_res.to_dict(),
                "wall_seconds": round(conf_res["wall_seconds"] + co2_res.wall_seconds, 2),
            }

        comp_name = conditions.primary_competitor.upper()
        comp_res = run_xtb_host_guest(
            host_smiles=smiles,
            guest_smiles=GUEST_SMILES_MAP.get(comp_name, GUEST_SMILES_MAP["CH4"]),
            work_dir=work_dir / f"{comp_name.lower()}_cluster",
            guest_name=comp_name,
            settings=self.settings,
            max_poses=3,
            use_crest=False,
        )
        sel_delta_e = None
        if co2_res.binding_energy_kj_mol is not None and comp_res.binding_energy_kj_mol is not None:
            sel_delta_e = comp_res.binding_energy_kj_mol - co2_res.binding_energy_kj_mol

        return {
            "converged": True,
            "chemisorbed": False,
            "conformer_xyz_paths": conf_res["conformer_xyz_paths"],
            "n_conformers": conf_res["n_conformers"],
            "crest_used": conf_res["crest_used"],
            "delta_e_co2_xtb_kj_mol": co2_res.binding_energy_kj_mol,
            "delta_e_comp_xtb_kj_mol": comp_res.binding_energy_kj_mol,
            "competitor": comp_name,
            "selectivity_delta_e_xtb_kj_mol": round(sel_delta_e, 3) if sel_delta_e is not None else None,
            "best_co2_complex_xyz": str(co2_res.best_complex_xyz) if co2_res.best_complex_xyz else None,
            "n_host_atoms": co2_res.n_host_atoms,
            "wall_seconds": round(
                conf_res["wall_seconds"] + co2_res.wall_seconds + comp_res.wall_seconds,
                2,
            ),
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
        if not tier1_data or not tier1_data.get("conformer_xyz_paths"):
            tier1_data = self.evaluate_tier1(smiles, inchikey, work_dir / "tier1_seed", conditions, methods)
            if not tier1_data.get("converged"):
                return {
                    "converged": False,
                    "chemisorbed": tier1_data.get("chemisorbed", False),
                    "error_type": tier1_data.get("error_type", "tier1_seed_failed"),
                    "error_detail": tier1_data.get("error_detail"),
                }

        conf_paths = [Path(p) for p in tier1_data["conformer_xyz_paths"][: methods.max_conformers_cosmo]]
        mol = Chem.MolFromSmiles(smiles)
        mw = float(Descriptors.MolWt(mol))

        # 1. Calibrated ORCA 6 `.orcacosmo` generation
        orca_cosmo = run_orca_cosmo_profile(
            conformer_xyz_paths=conf_paths,
            work_dir=work_dir / "orca_cosmo",
            method=methods.orca_cosmo_method,
            settings=self.settings,
        )
        wall_total = orca_cosmo.wall_seconds
        if not orca_cosmo.converged or not orca_cosmo.orcacosmo_paths:
            return {
                "converged": False,
                "chemisorbed": False,
                "error_type": orca_cosmo.error_type,
                "error_detail": orca_cosmo.error_detail,
                "orca_cosmo": orca_cosmo.to_dict(),
                "wall_seconds": round(wall_total, 2),
            }

        # 2. openCOSMO-RS liquid thermodynamics (Henry's law, selectivity, Delta H_abs, P_vap, working capacity)
        cosmo_metrics = run_cosmo_rs_solvent_analysis(
            solvent_orcacosmo_paths=orca_cosmo.orcacosmo_paths,
            solvent_mw_g_mol=mw,
            conditions=conditions,
            methods=methods,
            settings=self.settings,
        )

        # 3. Optional Psi4 SAPT0 on 1:1 solvent...CO2 cluster for mechanistic SAR diagnosis
        sapt_dict: dict[str, Any] | None = None
        if methods.run_sapt_in_solvent_regime and tier1_data.get("best_co2_complex_xyz"):
            sapt_res = run_psi4_sapt0(
                complex_xyz_path=Path(tier1_data["best_co2_complex_xyz"]),
                n_host_atoms=int(tier1_data["n_host_atoms"]),
                work_dir=work_dir / "psi4_sapt0",
                method=methods.psi4_sapt_method,
                settings=self.settings,
            )
            wall_total += sapt_res.wall_seconds
            sapt_dict = sapt_res.to_dict()

        return {
            "converged": True,
            "chemisorbed": False,
            **cosmo_metrics,
            "orca_cosmo": orca_cosmo.to_dict(),
            "sapt0": sapt_dict,
            "best_co2_complex_xyz": tier1_data.get("best_co2_complex_xyz"),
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

        # 1. Working capacity (prefer Tier 2A COSMO-RS mol/kg; fallback Tier 1 binding strength proxy)
        if t2.get("working_capacity_mol_kg") is not None:
            wc = float(t2["working_capacity_mol_kg"])
            wc_score = 1.0 - math.exp(-wc / 2.5)  # smooth saturation ~2.5-6 mol/kg
        elif t1.get("delta_e_co2_xtb_kj_mol") is not None:
            wc_score = max(0.0, min(1.0, -float(t1["delta_e_co2_xtb_kj_mol"]) / 35.0))
        else:
            wc_score = 0.0

        # 2. Selectivity (log10-scaled primary selectivity; penalize strong water affinity if H2O present)
        if t2.get("primary_selectivity") is not None:
            sel = max(1.0, float(t2["primary_selectivity"]))
            sel_score = min(1.0, math.log10(sel) / 2.3)  # S = 200 -> ~1.0
            if "H2O" in conditions.gas_mole_fractions and t2.get("selectivities", {}).get("CO2/H2O"):
                # Bonus/penalty for hydrophobic vs hydrophilic solvents in wet feeds
                h2o_ratio = float(t2["selectivities"]["CO2/H2O"])
                if h2o_ratio < 0.05:
                    sel_score *= 0.85
        elif t1.get("selectivity_delta_e_xtb_kj_mol") is not None:
            sel_score = max(0.0, min(1.0, (float(t1["selectivity_delta_e_xtb_kj_mol"]) + 5.0) / 30.0))
        else:
            sel_score = 0.0

        # 3. Regeneration sweet spot (Delta H_abs in physical capture window)
        delta_h = t2.get("delta_h_abs_kj_mol")
        if delta_h is None:
            delta_h = t1.get("delta_e_co2_xtb_kj_mol")
        ss = guardrails.sweet_spot
        regen_score = (
            _sweet_spot_score(float(delta_h), ss.delta_h_min_kj_mol, ss.delta_h_ideal_kj_mol, ss.delta_h_max_kj_mol)
            if delta_h is not None
            else 0.0
        )

        # 4. Low volatility (prefer COSMO-RS P_vap(T_abs) in Pa; fallback Joback Tb margin)
        pvap = t2.get("pvap_abs_pa")
        if pvap is not None and pvap > 0:
            # P_vap <= 10 Pa -> ~1.0; P_vap = 1000 Pa -> ~0.5; P_vap >= 50,000 Pa -> ~0.0
            vol_score = max(0.0, min(1.0, (5.0 - math.log10(max(float(pvap), 0.1))) / 4.5))
        elif t0.get("tb_k") is not None:
            margin = float(t0["tb_k"]) - conditions.temperature_abs_k
            vol_score = max(0.0, min(1.0, margin / 200.0))
        else:
            vol_score = 0.4

        # 5. Synthetic accessibility
        sa = float(t0.get("sa_score", 5.0))
        sa_score = max(0.0, min(1.0, (10.0 - sa) / 9.0))

        return {
            "working_capacity": round(wc_score, 4),
            "selectivity": round(sel_score, 4),
            "regen_sweet_spot": round(regen_score, 4),
            "low_volatility": round(vol_score, 4),
            "synthesizability": round(sa_score, 4),
        }
