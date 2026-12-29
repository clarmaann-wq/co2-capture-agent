"""Pluggable CaptureRegime abstraction, gas stream presets, and campaign configuration schemas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class OperatingConditions(BaseModel):
    """Thermodynamic operating conditions and gas feed composition for a capture campaign."""

    preset_name: str = "pre_combustion_biogas"
    temperature_abs_k: float = Field(default=298.15, ge=200.0, le=500.0)
    pressure_abs_bar: float = Field(default=20.0, gt=0.0, le=200.0)
    temperature_des_k: float = Field(default=298.15, ge=200.0, le=550.0)
    pressure_des_bar: float = Field(default=1.0, gt=0.0, le=100.0)
    swing_mode: Literal["PSA", "TSA", "PTSA"] = "PSA"
    gas_mole_fractions: dict[str, float] = Field(
        default_factory=lambda: {"CO2": 0.40, "CH4": 0.55, "H2O": 0.05}
    )
    primary_competitor: str = "CH4"


GAS_STREAM_PRESETS: dict[str, dict[str, Any]] = {
    "pre_combustion_biogas": {
        "preset_name": "pre_combustion_biogas",
        "temperature_abs_k": 298.15,
        "pressure_abs_bar": 20.0,
        "temperature_des_k": 298.15,
        "pressure_des_bar": 1.0,
        "swing_mode": "PSA",
        "gas_mole_fractions": {"CO2": 0.40, "CH4": 0.55, "H2O": 0.05},
        "primary_competitor": "CH4",
    },
    "pre_combustion_syngas": {
        "preset_name": "pre_combustion_syngas",
        "temperature_abs_k": 298.15,
        "pressure_abs_bar": 30.0,
        "temperature_des_k": 298.15,
        "pressure_des_bar": 1.0,
        "swing_mode": "PSA",
        "gas_mole_fractions": {"CO2": 0.35, "H2": 0.60, "N2": 0.05},
        "primary_competitor": "H2",
    },
    "post_combustion_flue": {
        "preset_name": "post_combustion_flue",
        "temperature_abs_k": 313.15,
        "pressure_abs_bar": 1.0,
        "temperature_des_k": 373.15,
        "pressure_des_bar": 1.0,
        "swing_mode": "TSA",
        "gas_mole_fractions": {"CO2": 0.12, "N2": 0.83, "H2O": 0.05},
        "primary_competitor": "N2",
    },
}


def get_preset_operating_conditions(preset_name: str) -> OperatingConditions:
    if preset_name not in GAS_STREAM_PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'. Valid: {sorted(GAS_STREAM_PRESETS)}")
    return OperatingConditions(**GAS_STREAM_PRESETS[preset_name])


class SweetSpotConfig(BaseModel):
    """Physisorption thermodynamic sweet spot: strong enough for uptake, mild enough for cheap regeneration."""

    delta_h_min_kj_mol: float = -38.0  # more negative risks chemisorption / high regen heat
    delta_h_max_kj_mol: float = -14.0  # less negative gives weak physical uptake
    delta_h_ideal_kj_mol: float = -24.0


class GuardrailConfig(BaseModel):
    """Tier 0 chemoinformatics and practical process constraints."""

    min_mw: float = 30.0
    max_mw: float = 380.0
    max_heavy_atoms: int = 26
    max_rotatable_bonds: int = 14
    max_sa_score: float = 4.5
    exclude_chemisorption: bool = True
    enforce_stability: bool = True
    enforce_liquid_window: bool = True
    min_boiling_point_margin_k: float = 25.0
    allow_fluorine: bool = True
    max_fluorine_atoms: int = 12
    blacklisted_smarts: list[str] = Field(default_factory=list)
    sweet_spot: SweetSpotConfig = Field(default_factory=SweetSpotConfig)


class BudgetConfig(BaseModel):
    """Hard campaign execution and cost guardrails."""

    max_iterations: int = Field(default=10, ge=1, le=200)
    proposals_per_iteration: int = Field(default=14, ge=4, le=50)
    tier2_promote_per_iteration: int = Field(default=3, ge=1, le=12)
    max_wall_clock_hours: float = Field(default=24.0, gt=0.0)
    max_tier2_jobs: int = Field(default=40, ge=1)
    max_llm_usd: float = Field(default=10.0, gt=0.0)
    hypervolume_plateau_iters: int = Field(default=4, ge=2)
    run_tier2b_on_champions: bool = False


class MethodConfig(BaseModel):
    """Computational chemistry protocol specification (hashed for cache provenance)."""

    tier1_method: str = "GFN2-xTB"
    use_crest: bool = True
    crest_ewin_kcal: float = 4.0
    max_conformers_cosmo: int = 3
    orca_binding_method: str = "r2SCAN-3c"
    orca_cosmo_method: str = "BP86 def2-TZVP"
    cosmo_rs_parametrization: str = "openCOSMORS24a"
    psi4_sapt_method: str = "sapt0/jun-cc-pVDZ"
    run_sapt_in_solvent_regime: bool = True
    openmm_n_solvent_molecules: int = 128
    openmm_prod_ns: float = 1.0


class CaptureRegime(ABC):
    """Abstract interface for a physical CO2 capture modality."""

    name: str
    display_name: str
    objective_names: list[str]  # All objectives transformed to "higher is better" for Pareto hypervolume

    @abstractmethod
    def evaluate_tier1(
        self,
        smiles: str,
        inchikey: str,
        work_dir: Path,
        conditions: OperatingConditions,
        methods: MethodConfig,
    ) -> dict[str, Any]:
        """Run fast semi-empirical Tier 1 physics (GFN2-xTB / CREST)."""

    @abstractmethod
    def evaluate_tier2a(
        self,
        smiles: str,
        inchikey: str,
        work_dir: Path,
        conditions: OperatingConditions,
        methods: MethodConfig,
        tier1_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run publication-grade Tier 2A QM / COSMO-RS / SAPT0 physics."""

    @abstractmethod
    def evaluate_tier2b(
        self,
        smiles: str,
        inchikey: str,
        work_dir: Path,
        conditions: OperatingConditions,
        methods: MethodConfig,
    ) -> dict[str, Any]:
        """Run optional Tier 2B high-fidelity OpenMM MD / FEP validation."""

    @abstractmethod
    def extract_objectives(
        self,
        properties: dict[str, Any],
        conditions: OperatingConditions,
        guardrails: GuardrailConfig,
    ) -> dict[str, float]:
        """
        Convert raw tier properties into standardized numeric objective values (higher is better)
        for Pareto-front ranking and hypervolume calculation.
        """
