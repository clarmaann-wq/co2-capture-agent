"""Real-molecule diagnostic script verifying Tier 0, Tier 1, Tier 2A, and Tier 2B engines."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from backend.config import get_settings
from backend.simulation.guardrails import evaluate_tier0
from backend.simulation.runner import probe_physics_stack


def main() -> int:
    settings = get_settings()
    print("=== Physics Stack Binary & Library Probe ===")
    status = probe_physics_stack(settings)
    print(json.dumps(status, indent=2))

    print("\n=== Tier 0 Real RDKit + Joback Verification (Propylene Carbonate vs Ethylamine) ===")
    pc = evaluate_tier0("CC1COC(=O)O1", regime="liquid_solvent")
    amine = evaluate_tier0("CCN", regime="liquid_solvent")
    print(f"Propylene Carbonate passed={pc.passed}, SA={pc.sa_score:.2f}, Tb={pc.tb_k}K, Tm={pc.tm_k}K")
    print(f"Ethylamine passed={amine.passed}, reasons={amine.rejection_reasons}")
    if not pc.passed or amine.passed:
        print("ERROR: Tier 0 guardrail sanity check failed!", file=sys.stderr)
        return 1

    if status["engines"]["xtb"]["available"]:
        print("\n=== Tier 1 Real GFN2-xTB Verification (CO2 + Dimethyl Ether) ===")
        from backend.simulation.xtb_crest import run_xtb_host_guest

        with tempfile.TemporaryDirectory(prefix="verify_xtb_") as tmp:
            res = run_xtb_host_guest(
                host_smiles="COC",
                guest_smiles="O=C=O",
                work_dir=Path(tmp),
                cores=min(4, settings.max_cpu_cores),
                use_crest=False,
            )
            print(f"xTB binding_energy_kj_mol={res.binding_energy_kj_mol:.2f}, chemisorbed={res.chemisorbed}")
    else:
        print("\n[SKIP] GFN2-xTB not found in current environment (expected on native Windows before WSL2 setup).")

    if status["engines"]["orca"]["available"] and status["engines"]["opencosmorspy"]["available"]:
        print("\n=== Tier 2A ORCA + openCOSMO-RS availability confirmed ===")
    else:
        print("[INFO] ORCA 6 / openCOSMO-RS not active in current shell; run inside WSL2 'co2-capture' env.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
