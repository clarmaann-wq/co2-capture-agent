"""Tier 2B high-fidelity liquid MD validation via Packmol + OpenFF Sage + OpenMM."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from backend.config import Settings, get_settings
from backend.regimes.base import MethodConfig, OperatingConditions
from backend.simulation.runner import PhysicsToolMissingError, resolve_executable, run_physics_command


_OPENMM_MD_SCRIPT = """
import json
import math
import sys
from pathlib import Path

import numpy as np
from openff.toolkit import ForceField, Molecule, Topology
from openff.units import unit as off_unit
import openmm
from openmm import app, unit

cfg = json.loads(sys.argv[1])
work_dir = Path(cfg["work_dir"])
smiles = cfg["smiles"]
n_mol = int(cfg["n_molecules"])
temp_k = float(cfg["temperature_k"])
press_bar = float(cfg["pressure_bar"])
prod_ns = float(cfg["prod_ns"])

# Build OpenFF molecule and estimate periodic box size (~0.9 g/cm3 initial loose packing)
mol = Molecule.from_smiles(smiles)
mol.generate_conformers(n_conformers=1)
mw_g_mol = sum(a.mass.m_as(off_unit.dalton) for a in mol.atoms)
mass_g = (n_mol * mw_g_mol) / 6.02214076e23
vol_cm3 = mass_g / 0.75  # loose initial density for Packmol stability
box_a = max(24.0, (vol_cm3 ** (1.0 / 3.0)) * 1e8)

monomer_pdb = work_dir / "monomer.pdb"
mol.to_file(str(monomer_pdb), file_format="pdb")

packmol_inp = work_dir / "packmol.inp"
box_pdb = work_dir / "liquid_box.pdb"
packmol_inp.write_text(
    f\"\"\"tolerance 2.2
filetype pdb
output {box_pdb}
structure {monomer_pdb}
  number {n_mol}
  inside box 0. 0. 0. {box_a:.2f} {box_a:.2f} {box_a:.2f}
end structure
\"\"\",
    encoding="utf-8",
)

import subprocess
proc = subprocess.run([cfg["packmol_bin"]], input=packmol_inp.read_text(), text=True, capture_output=True, check=False)
if proc.returncode != 0 or not box_pdb.is_file():
    raise RuntimeError(f"Packmol failed: {proc.stderr[-400:] or proc.stdout[-400:]}")

pdb = app.PDBFile(str(box_pdb))
ff = ForceField("openff-2.1.0.offxml")
off_top = Topology.from_molecules([mol] * n_mol)
off_top.box_vectors = np.eye(3) * (box_a / 10.0) * off_unit.nanometer
system = ff.create_openmm_system(off_top)
system.addForce(openmm.MonteCarloBarostat(press_bar * unit.bar, temp_k * unit.kelvin, 25))

integrator = openmm.LangevinMiddleIntegrator(
    temp_k * unit.kelvin,
    1.0 / unit.picosecond,
    0.002 * unit.picosecond,
)
platform = openmm.Platform.getPlatformByName("CPU")
sim = app.Simulation(pdb.topology, system, integrator, platform, {"Threads": str(cfg["cores"])})
sim.context.setPositions(pdb.positions)
sim.context.setPeriodicBoxVectors(
    openmm.Vec3(box_a / 10.0, 0, 0) * unit.nanometer,
    openmm.Vec3(0, box_a / 10.0, 0) * unit.nanometer,
    openmm.Vec3(0, 0, box_a / 10.0) * unit.nanometer,
)

sim.minimizeEnergy(maxIterations=1000)
sim.context.setVelocitiesToTemperature(temp_k * unit.kelvin)

# Short NPT equilibration (100 ps) + production (prod_ns)
sim.step(50_000)

prod_steps = max(50_000, int((prod_ns * 1000.0) / 0.002))
sample_interval = max(1000, prod_steps // 100)
densities = []
pot_energies = []
box_vols_nm3 = []

for _ in range(prod_steps // sample_interval):
    sim.step(sample_interval)
    st = sim.context.getState(getEnergy=True)
    bv = st.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3)
    pe_kj = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    rho_kg_m3 = (mass_g * 1e-3) / (bv * 1e-27)
    densities.append(rho_kg_m3)
    pot_energies.append(pe_kj)
    box_vols_nm3.append(bv)

out = {
    "converged": True,
    "n_molecules": n_mol,
    "temperature_k": temp_k,
    "pressure_bar": press_bar,
    "prod_ns": prod_ns,
    "density_kg_m3": round(float(np.mean(densities)), 2),
    "density_std_kg_m3": round(float(np.std(densities)), 2),
    "mean_potential_energy_kj_mol": round(float(np.mean(pot_energies)) / n_mol, 3),
    "mean_box_volume_nm3": round(float(np.mean(box_vols_nm3)), 3),
}
Path(cfg["result_json"]).write_text(json.dumps(out, indent=2), encoding="utf-8")
"""


def run_openmm_liquid_md(
    smiles: str,
    work_dir: Path,
    conditions: OperatingConditions,
    methods: MethodConfig,
    settings: Settings | None = None,
    cores: int | None = None,
) -> dict[str, Any]:
    """
    Run an NPT OpenMM liquid simulation using OpenFF Sage 2.1 + Packmol inside an isolated subprocess
    to validate physical liquid density and stability for Pareto-optimal solvent champions.
    """
    cfg = settings or get_settings()
    packmol_exe = resolve_executable(cfg.packmol_bin)
    if not packmol_exe:
        raise PhysicsToolMissingError("packmol binary not found in PATH.")
    try:
        import openmm  # noqa: F401
        import openff.toolkit  # noqa: F401
    except ImportError as exc:
        raise PhysicsToolMissingError(
            "OpenMM / openff-toolkit not installed. Run inside the WSL2 'co2-capture' conda environment."
        ) from exc

    work_dir.mkdir(parents=True, exist_ok=True)
    script_path = work_dir / "run_openmm_npt.py"
    script_path.write_text(_OPENMM_MD_SCRIPT, encoding="utf-8")
    result_json = work_dir / "openmm_result.json"

    n_cores = cores or cfg.tier2_cores_per_job
    payload = json.dumps(
        {
            "work_dir": str(work_dir),
            "smiles": smiles,
            "n_molecules": methods.openmm_n_solvent_molecules,
            "temperature_k": conditions.temperature_abs_k,
            "pressure_bar": max(1.0, conditions.pressure_abs_bar),
            "prod_ns": methods.openmm_prod_ns,
            "packmol_bin": packmol_exe,
            "cores": n_cores,
            "result_json": str(result_json),
        }
    )

    cmd = run_physics_command(
        [sys.executable, str(script_path), payload],
        cwd=work_dir,
        timeout_s=cfg.tier2_md_timeout_s,
        cores=n_cores,
    )
    (work_dir / "openmm.log").write_text(cmd.stdout + "\n--- STDERR ---\n" + cmd.stderr, encoding="utf-8")

    if cmd.timed_out:
        return {
            "converged": False,
            "error_type": "timeout",
            "error_detail": f"OpenMM MD timed out after {cfg.tier2_md_timeout_s}s",
            "wall_seconds": cmd.wall_seconds,
        }
    if cmd.returncode != 0 or not result_json.is_file():
        return {
            "converged": False,
            "error_type": "openmm_md_failed",
            "error_detail": (cmd.stderr + "\n" + cmd.stdout)[-800:],
            "wall_seconds": cmd.wall_seconds,
        }

    data = json.loads(result_json.read_text(encoding="utf-8"))
    data["wall_seconds"] = round(cmd.wall_seconds, 2)
    return data
