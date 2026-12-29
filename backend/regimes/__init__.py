"""Pluggable capture regime registry and implementations."""

from backend.config import Settings
from backend.regimes.base import (
    BudgetConfig,
    CaptureRegime,
    GAS_STREAM_PRESETS,
    GuardrailConfig,
    MethodConfig,
    OperatingConditions,
    SweetSpotConfig,
    get_preset_operating_conditions,
)

REGIME_DISPLAY_NAMES: dict[str, str] = {
    "host_guest": "Host–Guest Molecular Binding (DFT BSSE + SAPT0)",
    "liquid_solvent": "Liquid Physical Solvents (ORCA + openCOSMO-RS + OpenMM)",
}


def get_regime(name: str, settings: Settings | None = None) -> CaptureRegime:
    if name == "host_guest":
        from backend.regimes.host_guest import HostGuestRegime

        return HostGuestRegime(settings=settings)
    if name == "liquid_solvent":
        from backend.regimes.liquid_solvent import LiquidSolventRegime

        return LiquidSolventRegime(settings=settings)
    raise ValueError(f"Unknown capture regime '{name}'. Available: {sorted(REGIME_DISPLAY_NAMES)}")


__all__ = [
    "BudgetConfig",
    "CaptureRegime",
    "GAS_STREAM_PRESETS",
    "GuardrailConfig",
    "MethodConfig",
    "OperatingConditions",
    "REGIME_DISPLAY_NAMES",
    "SweetSpotConfig",
    "get_preset_operating_conditions",
    "get_regime",
]
