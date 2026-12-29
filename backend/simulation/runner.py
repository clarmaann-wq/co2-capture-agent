"""Safe subprocess execution, environment diagnostics, and provenance hashing for physics engines."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import os
import platform
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.config import Settings


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str
    wall_seconds: float
    timed_out: bool = False


class PhysicsToolMissingError(RuntimeError):
    """Raised when a required external quantum chemistry or MD executable is unavailable."""


def resolve_executable(cmd: str) -> str | None:
    """Resolve an executable from an explicit path or system PATH."""
    expanded = os.path.expanduser(os.path.expandvars(cmd))
    p = Path(expanded)
    if p.is_file():
        return str(p)
    return shutil.which(expanded)


def run_physics_command(
    args: list[str],
    cwd: Path,
    timeout_s: int,
    cores: int = 4,
    stdin_text: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> CommandResult:
    """Execute a real external physics binary inside an isolated working directory."""
    cwd.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": str(cores),
            "OPENBLAS_NUM_THREADS": str(cores),
            "MKL_NUM_THREADS": str(cores),
            "OMP_STACKSIZE": "4G",
        }
    )
    if extra_env:
        env.update(extra_env)

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            args,
            cwd=str(cwd),
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
        return CommandResult(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            wall_seconds=round(time.monotonic() - t0, 3),
            timed_out=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return CommandResult(
            returncode=124,
            stdout=stdout,
            stderr=stderr,
            wall_seconds=round(time.monotonic() - t0, 3),
            timed_out=True,
        )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _probe_binary(cmd: str, version_args: list[str]) -> dict[str, Any]:
    resolved = resolve_executable(cmd)
    if not resolved:
        return {"available": False, "path": None, "version": None}
    try:
        proc = subprocess.run(
            [resolved, *version_args],
            capture_output=True,
            text=True,
            timeout=10,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip().splitlines()
        version_line = next((line.strip() for line in out if line.strip()), "detected")
        return {"available": True, "path": resolved, "version": version_line[:160]}
    except Exception as exc:  # noqa: BLE001
        return {"available": True, "path": resolved, "version": f"probe error: {exc}"}


def _probe_python_pkg(import_name: str, dist_name: str | None = None) -> dict[str, Any]:
    try:
        spec = importlib.util.find_spec(import_name)
        if spec is None:
            return {"available": False, "version": None}
        try:
            ver = importlib.metadata.version(dist_name or import_name.split(".")[0])
        except importlib.metadata.PackageNotFoundError:
            ver = "installed"
        return {"available": True, "version": str(ver)}
    except Exception:  # noqa: BLE001
        return {"available": False, "version": None}


def probe_physics_stack(settings: Settings) -> dict[str, Any]:
    """Return live availability & version provenance for every engine in Tier 0 - Tier 2B."""
    engines = {
        "rdkit": _probe_python_pkg("rdkit"),
        "thermo": _probe_python_pkg("thermo"),
        "xtb": _probe_binary(settings.xtb_bin, ["--version"]),
        "crest": _probe_binary(settings.crest_bin, ["--version"]),
        "orca": _probe_binary(settings.orca_bin, ["-v"]),
        "opencosmorspy": _probe_python_pkg("opencosmorspy"),
        "psi4": _probe_python_pkg("psi4"),
        "openmm": _probe_python_pkg("openmm"),
        "openff": _probe_python_pkg("openff.toolkit", "openff-toolkit"),
        "packmol": _probe_binary(settings.packmol_bin, ["--help"]),
    }

    tier_readiness = {
        "tier0_guardrails": engines["rdkit"]["available"],
        "tier1_xtb_crest": engines["xtb"]["available"],
        "tier2a_host_guest": engines["orca"]["available"] and engines["psi4"]["available"],
        "tier2a_liquid_solvent": engines["orca"]["available"] and engines["opencosmorspy"]["available"],
        "tier2b_openmm_md": (
            engines["openmm"]["available"]
            and engines["openff"]["available"]
            and engines["packmol"]["available"]
        ),
    }

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_cores_configured": settings.max_cpu_cores,
        "engines": engines,
        "tier_readiness": tier_readiness,
    }
