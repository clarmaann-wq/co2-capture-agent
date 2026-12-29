"""Load industrial physical CO2 capture baselines and run calibration parity benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from backend.config import get_settings
from backend.regimes.base import MethodConfig, get_preset_operating_conditions

BASELINES_FILE = Path(__file__).resolve().parent / "industrial_baselines.yaml"


def load_baselines(regime: str | None = None) -> list[dict[str, Any]]:
    data = yaml.safe_load(BASELINES_FILE.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = data.get("baselines", [])
    if regime:
        return [b for b in items if regime in b.get("regimes", [])]
    return items


def run_calibration_benchmark(
    regime_name: str = "liquid_solvent",
    preset: str = "pre_combustion_biogas",
    tier2: bool = True,
    output_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Run real physics engines on industrial baselines and compare against experimental literature."""
    from backend.regimes.host_guest import HostGuestRegime
    from backend.regimes.liquid_solvent import LiquidSolventRegime
    from backend.simulation.guardrails import evaluate_tier0

    settings = get_settings()
    conditions = get_preset_operating_conditions(preset)
    methods = MethodConfig()
    regime = LiquidSolventRegime(settings) if regime_name == "liquid_solvent" else HostGuestRegime(settings)

    out_root = output_dir or (settings.resolved_outputs_dir / "benchmarks" / regime_name)
    out_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for item in load_baselines(regime_name):
        t0 = evaluate_tier0(
            item["smiles"],
            regime=regime_name,
            operating_temp_k=conditions.temperature_abs_k,
            guardrails={"enforce_liquid_window": False},  # Always include calibration references
        )
        entry: dict[str, Any] = {
            "name": item["name"],
            "short_name": item["short_name"],
            "smiles": t0.canonical_smiles or item["smiles"],
            "inchikey": t0.inchikey,
            "experimental": item.get("experimental", {}),
            "tier0": t0.to_dict(),
        }
        mol_dir = out_root / (item["short_name"].lower())
        try:
            t1 = regime.evaluate_tier1(entry["smiles"], entry["inchikey"], mol_dir / "tier1", conditions, methods)
            entry["tier1"] = t1
            if tier2 and t1.get("converged", False) and not t1.get("chemisorbed", False):
                t2 = regime.evaluate_tier2a(
                    entry["smiles"],
                    entry["inchikey"],
                    mol_dir / "tier2a",
                    conditions,
                    methods,
                    tier1_data=t1,
                )
                entry["tier2a"] = t2
        except Exception as exc:  # noqa: BLE001
            entry["error"] = str(exc)

        results.append(entry)

    (out_root / "benchmark_results.json").write_text(
        json.dumps(results, indent=2, default=str),
        encoding="utf-8",
    )
    return results
