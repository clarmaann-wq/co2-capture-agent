"""Tier 2A energy decomposition analysis: Psi4 SAPT0 (electrostatics, exchange, induction, dispersion)."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.config import Settings, get_settings
from backend.simulation.runner import PhysicsToolMissingError, run_physics_command
from backend.simulation.topology import read_xyz_file

HARTREE_TO_KJ_MOL = 2625.4996394799


@dataclass
class SAPT0Result:
    converged: bool
    method: str
    elst_kj_mol: float | None = None
    exch_kj_mol: float | None = None
    ind_kj_mol: float | None = None
    disp_kj_mol: float | None = None
    total_kj_mol: float | None = None
    electrostatic_fraction: float | None = None
    dispersion_fraction: float | None = None
    induction_fraction: float | None = None
    wall_seconds: float = 0.0
    error_type: str | None = None
    error_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "converged": self.converged,
            "method": self.method,
            "elst_kj_mol": round(self.elst_kj_mol, 3) if self.elst_kj_mol is not None else None,
            "exch_kj_mol": round(self.exch_kj_mol, 3) if self.exch_kj_mol is not None else None,
            "ind_kj_mol": round(self.ind_kj_mol, 3) if self.ind_kj_mol is not None else None,
            "disp_kj_mol": round(self.disp_kj_mol, 3) if self.disp_kj_mol is not None else None,
            "total_kj_mol": round(self.total_kj_mol, 3) if self.total_kj_mol is not None else None,
            "electrostatic_fraction": round(self.electrostatic_fraction, 3)
            if self.electrostatic_fraction is not None
            else None,
            "dispersion_fraction": round(self.dispersion_fraction, 3)
            if self.dispersion_fraction is not None
            else None,
            "induction_fraction": round(self.induction_fraction, 3)
            if self.induction_fraction is not None
            else None,
            "wall_seconds": round(self.wall_seconds, 2),
            "error_type": self.error_type,
            "error_detail": self.error_detail,
        }


_PSI4_RUNNER_SCRIPT = """
import json
import sys
import psi4

cfg = json.loads(sys.argv[1])
psi4.set_memory(f"{cfg['memory_gb']} GB")
psi4.set_num_threads(int(cfg['cores']))
psi4.core.set_output_file(cfg['output_file'], False)

mol = psi4.geometry(cfg['dimer_string'])
psi4.set_options({
    'scf_type': 'df',
    'freeze_core': 'true',
    'guess': 'sad',
    'e_convergence': 1e-7,
    'd_convergence': 1e-6,
})

psi4.energy(cfg['method'], molecule=mol)
out = {
    'elst_eh': float(psi4.variable('SAPT ELST ENERGY')),
    'exch_eh': float(psi4.variable('SAPT EXCH ENERGY')),
    'ind_eh': float(psi4.variable('SAPT IND ENERGY')),
    'disp_eh': float(psi4.variable('SAPT DISP ENERGY')),
    'total_eh': float(psi4.variable('SAPT TOTAL ENERGY')),
}
with open(cfg['result_json'], 'w', encoding='utf-8') as f:
    json.dump(out, f)
"""


def run_psi4_sapt0(
    complex_xyz_path: Path,
    n_host_atoms: int,
    work_dir: Path,
    method: str = "sapt0/jun-cc-pVDZ",
    settings: Settings | None = None,
    cores: int | None = None,
) -> SAPT0Result:
    """
    Execute Psi4 SAPT0 energy decomposition in an isolated Python subprocess so C++ memory
    and scratch state remain bounded and clean.
    """
    cfg = settings or get_settings()
    try:
        import psi4  # noqa: F401
    except ImportError as exc:
        raise PhysicsToolMissingError(
            "Psi4 is not installed in the active Python environment. Run inside WSL2 'co2-capture'."
        ) from exc

    work_dir.mkdir(parents=True, exist_ok=True)
    geom = read_xyz_file(complex_xyz_path)
    host_lines = [
        f"  {sym} {x:.8f} {y:.8f} {z:.8f}"
        for sym, (x, y, z) in zip(geom.symbols[:n_host_atoms], geom.coords[:n_host_atoms])
    ]
    guest_lines = [
        f"  {sym} {x:.8f} {y:.8f} {z:.8f}"
        for sym, (x, y, z) in zip(geom.symbols[n_host_atoms:], geom.coords[n_host_atoms:])
    ]
    dimer_str = (
        "0 1\n"
        + "\n".join(host_lines)
        + "\n--\n0 1\n"
        + "\n".join(guest_lines)
        + "\nunits angstrom\nno_reorient\nno_com\nsymmetry c1\n"
    )

    script_path = work_dir / "run_sapt0.py"
    script_path.write_text(_PSI4_RUNNER_SCRIPT, encoding="utf-8")
    result_json = work_dir / "sapt0_result.json"
    psi4_out = work_dir / "psi4_sapt0.out"

    n_cores = cores or cfg.tier2_cores_per_job
    payload = json.dumps(
        {
            "memory_gb": cfg.psi4_memory_gb,
            "cores": n_cores,
            "output_file": str(psi4_out),
            "result_json": str(result_json),
            "dimer_string": dimer_str,
            "method": method,
        }
    )

    cmd = run_physics_command(
        [sys.executable, str(script_path), payload],
        cwd=work_dir,
        timeout_s=cfg.tier2_sapt_timeout_s,
        cores=n_cores,
        extra_env={"PSI_SCRATCH": str(work_dir)},
    )

    res = SAPT0Result(converged=False, method=method, wall_seconds=cmd.wall_seconds)
    if cmd.timed_out:
        res.error_type = "timeout"
        res.error_detail = f"Psi4 SAPT0 timed out after {cfg.tier2_sapt_timeout_s}s"
        return res
    if cmd.returncode != 0 or not result_json.is_file():
        res.error_type = "psi4_sapt0_failed"
        res.error_detail = (cmd.stderr + "\n" + cmd.stdout)[-800:]
        return res

    raw = json.loads(result_json.read_text(encoding="utf-8"))
    elst = raw["elst_eh"] * HARTREE_TO_KJ_MOL
    exch = raw["exch_eh"] * HARTREE_TO_KJ_MOL
    ind = raw["ind_eh"] * HARTREE_TO_KJ_MOL
    disp = raw["disp_eh"] * HARTREE_TO_KJ_MOL
    tot = raw["total_eh"] * HARTREE_TO_KJ_MOL

    # Relative breakdown of attractive terms (elst + ind + disp)
    attr_sum = abs(min(elst, 0.0)) + abs(min(ind, 0.0)) + abs(min(disp, 0.0))
    res.converged = True
    res.elst_kj_mol = elst
    res.exch_kj_mol = exch
    res.ind_kj_mol = ind
    res.disp_kj_mol = disp
    res.total_kj_mol = tot
    if attr_sum > 1e-6:
        res.electrostatic_fraction = abs(min(elst, 0.0)) / attr_sum
        res.induction_fraction = abs(min(ind, 0.0)) / attr_sum
        res.dispersion_fraction = abs(min(disp, 0.0)) / attr_sum
    return res
