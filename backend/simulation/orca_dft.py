"""Tier 2A publication-grade DFT engine: ORCA 6 BSSE-corrected binding and calibrated .orcacosmo generation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.config import Settings, get_settings
from backend.simulation.runner import PhysicsToolMissingError, resolve_executable, run_physics_command
from backend.simulation.topology import (
    TopologyReport,
    XYZGeometry,
    read_xyz_file,
    verify_host_guest_topology,
)

HARTREE_TO_KJ_MOL = 2625.4996394799


@dataclass
class ORCABindingResult:
    converged: bool
    method: str
    delta_e_raw_kj_mol: float | None = None
    delta_e_bsse_kj_mol: float | None = None
    bsse_correction_kj_mol: float | None = None
    deformation_kj_mol: float | None = None
    chemisorbed: bool = False
    topology: TopologyReport | None = None
    optimized_complex_xyz: Path | None = None
    wall_seconds: float = 0.0
    error_type: str | None = None
    error_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "converged": self.converged,
            "method": self.method,
            "delta_e_raw_kj_mol": round(self.delta_e_raw_kj_mol, 3) if self.delta_e_raw_kj_mol is not None else None,
            "delta_e_bsse_kj_mol": round(self.delta_e_bsse_kj_mol, 3) if self.delta_e_bsse_kj_mol is not None else None,
            "bsse_correction_kj_mol": round(self.bsse_correction_kj_mol, 3)
            if self.bsse_correction_kj_mol is not None
            else None,
            "deformation_kj_mol": round(self.deformation_kj_mol, 3) if self.deformation_kj_mol is not None else None,
            "chemisorbed": self.chemisorbed,
            "topology": self.topology.to_dict() if self.topology else None,
            "optimized_complex_xyz": str(self.optimized_complex_xyz) if self.optimized_complex_xyz else None,
            "wall_seconds": round(self.wall_seconds, 2),
            "error_type": self.error_type,
            "error_detail": self.error_detail,
        }


@dataclass
class ORCACosmoResult:
    converged: bool
    method: str
    orcacosmo_paths: list[Path] = field(default_factory=list)
    gas_energies_hartree: list[float] = field(default_factory=list)
    cosmo_energies_hartree: list[float] = field(default_factory=list)
    wall_seconds: float = 0.0
    error_type: str | None = None
    error_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "converged": self.converged,
            "method": self.method,
            "orcacosmo_paths": [str(p) for p in self.orcacosmo_paths],
            "gas_energies_hartree": self.gas_energies_hartree,
            "cosmo_energies_hartree": self.cosmo_energies_hartree,
            "wall_seconds": round(self.wall_seconds, 2),
            "error_type": self.error_type,
            "error_detail": self.error_detail,
        }


def _parse_orca_final_energy(output_text: str) -> float | None:
    matches = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", output_text)
    if not matches:
        return None
    return float(matches[-1])


def _orca_terminated_normally(output_text: str) -> bool:
    return "****ORCA TERMINATED NORMALLY****" in output_text


def _format_xyz_block(geom: XYZGeometry, ghost_indices: set[int] | None = None) -> str:
    ghosts = ghost_indices or set()
    lines: list[str] = []
    for idx, (sym, (x, y, z)) in enumerate(zip(geom.symbols, geom.coords)):
        label = f"{sym}:" if idx in ghosts else sym
        lines.append(f"  {label:<4s} {x:14.8f} {y:14.8f} {z:14.8f}")
    return "\n".join(lines)


def _run_orca_job_with_retries(
    orca_exe: str,
    work_dir: Path,
    job_name: str,
    header_keywords: str,
    extra_blocks: str,
    xyz_block: str,
    cores: int,
    maxcore_mb: int,
    timeout_s: int,
    charge: int = 0,
    mult: int = 1,
) -> tuple[bool, float | None, str, float, str | None]:
    """Run an ORCA 6 job with a bounded 3-step SCF convergence retry ladder."""
    work_dir.mkdir(parents=True, exist_ok=True)
    scf_ladder = ["", "SlowConv", "VerySlowConv KDIIS"]
    total_wall = 0.0
    last_tail = ""

    for attempt, scf_kw in enumerate(scf_ladder):
        inp_path = work_dir / f"{job_name}.inp"
        pal_block = f"%pal nprocs {cores} end\n" if cores > 1 else ""
        inp_text = (
            f"! {header_keywords} {scf_kw}\n"
            f"%maxcore {maxcore_mb}\n"
            f"{pal_block}"
            f"{extra_blocks}\n"
            f"* xyz {charge} {mult}\n"
            f"{xyz_block}\n"
            "*\n"
        )
        inp_path.write_text(inp_text, encoding="utf-8")

        cmd = run_physics_command(
            [orca_exe, str(inp_path)],
            cwd=work_dir,
            timeout_s=timeout_s,
            cores=1,  # ORCA handles parallelism internally via %pal / OpenMPI
        )
        total_wall += cmd.wall_seconds
        out_path = work_dir / f"{job_name}.out"
        out_path.write_text(cmd.stdout, encoding="utf-8")

        if cmd.timed_out:
            return False, None, cmd.stdout[-800:], total_wall, "timeout"
        if cmd.returncode == 0 and _orca_terminated_normally(cmd.stdout):
            energy = _parse_orca_final_energy(cmd.stdout)
            if energy is not None:
                return True, energy, cmd.stdout[-800:], total_wall, None

        last_tail = (cmd.stderr + "\n" + cmd.stdout)[-800:]

    return False, None, last_tail, total_wall, "orca_scf_or_opt_failed"


def run_orca_bsse_binding(
    complex_xyz_path: Path,
    n_host_atoms: int,
    work_dir: Path,
    guest_name: str = "CO2",
    method: str = "r2SCAN-3c",
    settings: Settings | None = None,
    cores: int | None = None,
) -> ORCABindingResult:
    """
    Optimize a Host...Guest complex with ORCA 6 DFT, verify non-covalent topology,
    and compute Boys-Bernardi Counterpoise (CP) BSSE-corrected binding energy.
    """
    cfg = settings or get_settings()
    orca_exe = resolve_executable(cfg.orca_bin)
    if not orca_exe:
        raise PhysicsToolMissingError(
            f"ORCA 6 binary not found at '{cfg.orca_bin}'. Download academic ORCA 6 and set ORCA_BIN in .env."
        )

    n_cores = cores or cfg.tier2_cores_per_job
    pre_geom = read_xyz_file(complex_xyz_path)
    res = ORCABindingResult(converged=False, method=method)

    # 1. Optimize complex geometry at DFT level
    opt_dir = work_dir / "complex_opt"
    ok, e_complex, tail, wall, err = _run_orca_job_with_retries(
        orca_exe=orca_exe,
        work_dir=opt_dir,
        job_name="complex",
        header_keywords=f"{method} Opt TightSCF",
        extra_blocks="%geom MaxIter 150 end",
        xyz_block=_format_xyz_block(pre_geom),
        cores=n_cores,
        maxcore_mb=cfg.orca_maxcore_mb,
        timeout_s=cfg.tier2_dft_timeout_s,
    )
    res.wall_seconds += wall
    opt_xyz = opt_dir / "complex.xyz"
    if not ok or e_complex is None or not opt_xyz.is_file():
        res.error_type = err or "complex_opt_failed"
        res.error_detail = tail
        return res

    # 2. Verify post-DFT geometry did not form covalent chemisorption bonds
    post_geom = read_xyz_file(opt_xyz)
    topo = verify_host_guest_topology(
        pre_geom=pre_geom,
        post_geom=post_geom,
        n_host_atoms=n_host_atoms,
        guest_name=guest_name,
    )
    res.topology = topo
    res.optimized_complex_xyz = opt_xyz
    if topo.chemisorbed or not topo.passed:
        res.chemisorbed = topo.chemisorbed
        res.error_type = "unintended_chemisorption_dft" if topo.chemisorbed else "topology_rearranged_dft"
        res.error_detail = "; ".join(topo.reasons)
        return res

    n_total = post_geom.n_atoms
    host_indices = set(range(0, n_host_atoms))
    guest_indices = set(range(n_host_atoms, n_total))

    host_in_complex = XYZGeometry(
        symbols=post_geom.symbols[:n_host_atoms],
        coords=post_geom.coords[:n_host_atoms].copy(),
    )
    guest_in_complex = XYZGeometry(
        symbols=post_geom.symbols[n_host_atoms:],
        coords=post_geom.coords[n_host_atoms:].copy(),
    )

    # 3. Counterpoise ghost-atom single points + relaxed monomers
    sp_jobs = {
        "host_ghost": (_format_xyz_block(post_geom, ghost_indices=guest_indices), f"{method} TightSCF"),
        "guest_ghost": (_format_xyz_block(post_geom, ghost_indices=host_indices), f"{method} TightSCF"),
        "host_sp": (_format_xyz_block(host_in_complex), f"{method} TightSCF"),
        "guest_sp": (_format_xyz_block(guest_in_complex), f"{method} TightSCF"),
        "host_rel": (_format_xyz_block(host_in_complex), f"{method} Opt TightSCF"),
        "guest_rel": (_format_xyz_block(guest_in_complex), f"{method} Opt TightSCF"),
    }
    energies: dict[str, float] = {}
    for name, (xyz_blk, kw) in sp_jobs.items():
        j_ok, j_e, j_tail, j_wall, j_err = _run_orca_job_with_retries(
            orca_exe=orca_exe,
            work_dir=work_dir / name,
            job_name=name,
            header_keywords=kw,
            extra_blocks="",
            xyz_block=xyz_blk,
            cores=n_cores,
            maxcore_mb=cfg.orca_maxcore_mb,
            timeout_s=cfg.tier2_dft_timeout_s,
        )
        res.wall_seconds += j_wall
        if not j_ok or j_e is None:
            res.error_type = j_err or f"{name}_failed"
            res.error_detail = j_tail
            return res
        energies[name] = j_e

    # Boys-Bernardi CP interaction energy + monomer deformation energy
    e_int_raw = (e_complex - energies["host_sp"] - energies["guest_sp"]) * HARTREE_TO_KJ_MOL
    e_int_cp = (e_complex - energies["host_ghost"] - energies["guest_ghost"]) * HARTREE_TO_KJ_MOL
    e_def = (
        (energies["host_sp"] - energies["host_rel"])
        + (energies["guest_sp"] - energies["guest_rel"])
    ) * HARTREE_TO_KJ_MOL

    res.converged = True
    res.delta_e_raw_kj_mol = e_int_raw + e_def
    res.delta_e_bsse_kj_mol = e_int_cp + e_def
    res.bsse_correction_kj_mol = e_int_cp - e_int_raw
    res.deformation_kj_mol = e_def
    return res


def run_orca_cosmo_profile(
    conformer_xyz_paths: list[Path],
    work_dir: Path,
    method: str = "BP86 def2-TZVP",
    settings: Settings | None = None,
    cores: int | None = None,
) -> ORCACosmoResult:
    """
    Generate calibrated ORCA 6 `.orcacosmo` surface files for openCOSMO-RS (`openCOSMORS24a` / `orca_2021`).
    Runs CPCM(infinity) optimization + single-point surface generation and gas-phase reference energy.
    """
    cfg = settings or get_settings()
    orca_exe = resolve_executable(cfg.orca_bin)
    if not orca_exe:
        raise PhysicsToolMissingError(
            f"ORCA 6 binary not found at '{cfg.orca_bin}'. Download academic ORCA 6 and set ORCA_BIN in .env."
        )

    n_cores = cores or cfg.tier2_cores_per_job
    res = ORCACosmoResult(converged=False, method=method)

    # ORCA 6 native openCOSMO-RS surface output block (infinite dielectric ideal conductor cavity)
    cpcm_block = (
        "%cpcm\n"
        "  epsilon 1e30\n"
        "  surfacetype vdw_gaussian\n"
        "  ndiv 6\n"
        "end"
    )

    for idx, xyz_path in enumerate(conformer_xyz_paths):
        conf_dir = work_dir / f"conf_{idx:02d}"
        geom = read_xyz_file(xyz_path)

        # 1. CPCM(inf) optimization -> writes `cosmo_conf.cpcm` / `cosmo_conf.orcacosmo`
        ok_c, e_cosmo, tail_c, wall_c, err_c = _run_orca_job_with_retries(
            orca_exe=orca_exe,
            work_dir=conf_dir / "cosmo",
            job_name="cosmo_conf",
            header_keywords=f"{method} Opt TightSCF CPCM",
            extra_blocks=cpcm_block,
            xyz_block=_format_xyz_block(geom),
            cores=n_cores,
            maxcore_mb=cfg.orca_maxcore_mb,
            timeout_s=cfg.tier2_dft_timeout_s,
        )
        res.wall_seconds += wall_c
        if not ok_c or e_cosmo is None:
            res.error_type = err_c or "orca_cosmo_failed"
            res.error_detail = tail_c
            continue

        # Locate ORCA 6 `.orcacosmo` (preferred) or `.cpcm` output
        orcacosmo_file = conf_dir / "cosmo" / "cosmo_conf.orcacosmo"
        if not orcacosmo_file.is_file():
            cpcm_file = conf_dir / "cosmo" / "cosmo_conf.cpcm"
            if cpcm_file.is_file():
                orcacosmo_file = cpcm_file

        opt_geom_path = conf_dir / "cosmo" / "cosmo_conf.xyz"
        if not orcacosmo_file.is_file() or not opt_geom_path.is_file():
            res.error_type = "orcacosmo_file_missing"
            res.error_detail = f"Expected .orcacosmo/.cpcm output in {conf_dir / 'cosmo'}"
            continue

        # 2. Gas-phase single point at same level (required by openCOSMO-RS for P_vap & Delta G_solv)
        opt_geom = read_xyz_file(opt_geom_path)
        ok_g, e_gas, tail_g, wall_g, err_g = _run_orca_job_with_retries(
            orca_exe=orca_exe,
            work_dir=conf_dir / "gas",
            job_name="gas_conf",
            header_keywords=f"{method} TightSCF",
            extra_blocks="",
            xyz_block=_format_xyz_block(opt_geom),
            cores=n_cores,
            maxcore_mb=cfg.orca_maxcore_mb,
            timeout_s=cfg.tier2_dft_timeout_s,
        )
        res.wall_seconds += wall_g
        if not ok_g or e_gas is None:
            res.error_type = err_g or "orca_gas_sp_failed"
            res.error_detail = tail_g
            continue

        res.orcacosmo_paths.append(orcacosmo_file)
        res.cosmo_energies_hartree.append(e_cosmo)
        res.gas_energies_hartree.append(e_gas)

    res.converged = len(res.orcacosmo_paths) > 0
    return res
