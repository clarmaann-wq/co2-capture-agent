"""Pre- vs. post-optimization 3D topology & covalent CO2 chemisorption detector."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Cordero et al. (2008) covalent radii in Angstroms
COVALENT_RADII: dict[str, float] = {
    "H": 0.31,
    "B": 0.84,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "Si": 1.11,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "Br": 1.20,
    "I": 1.39,
}


@dataclass
class XYZGeometry:
    symbols: list[str]
    coords: np.ndarray  # shape (N, 3) in Angstroms
    comment: str = ""

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    def to_xyz_string(self) -> str:
        lines = [str(self.n_atoms), self.comment]
        for sym, (x, y, z) in zip(self.symbols, self.coords):
            lines.append(f"{sym:<2s} {x:14.8f} {y:14.8f} {z:14.8f}")
        return "\n".join(lines) + "\n"


@dataclass
class TopologyReport:
    passed: bool
    chemisorbed: bool = False
    host_rearranged: bool = False
    guest_dissociated: bool = False
    co2_angle_deg: float | None = None
    co2_max_co_bond_ang: float | None = None
    min_host_guest_dist_ang: float | None = None
    max_intermolecular_wbo: float | None = None
    formed_intermolecular_bonds: list[tuple[int, int, float]] = field(default_factory=list)
    broken_host_bonds: list[tuple[int, int]] = field(default_factory=list)
    formed_host_bonds: list[tuple[int, int]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "chemisorbed": self.chemisorbed,
            "host_rearranged": self.host_rearranged,
            "guest_dissociated": self.guest_dissociated,
            "co2_angle_deg": round(self.co2_angle_deg, 2) if self.co2_angle_deg is not None else None,
            "co2_max_co_bond_ang": round(self.co2_max_co_bond_ang, 4) if self.co2_max_co_bond_ang is not None else None,
            "min_host_guest_dist_ang": round(self.min_host_guest_dist_ang, 3)
            if self.min_host_guest_dist_ang is not None
            else None,
            "max_intermolecular_wbo": round(self.max_intermolecular_wbo, 3)
            if self.max_intermolecular_wbo is not None
            else None,
            "formed_intermolecular_bonds": self.formed_intermolecular_bonds,
            "broken_host_bonds": self.broken_host_bonds,
            "formed_host_bonds": self.formed_host_bonds,
            "reasons": self.reasons,
        }


def parse_xyz(text: str) -> XYZGeometry:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError("XYZ input too short")
    n_atoms = int(lines[0])
    # Handle case where comment line might be empty in original text
    raw_lines = text.splitlines()
    comment = raw_lines[1].strip() if len(raw_lines) > 1 else ""
    atom_lines = [ln.strip() for ln in raw_lines[2:] if ln.strip()][:n_atoms]
    if len(atom_lines) != n_atoms:
        raise ValueError(f"Expected {n_atoms} atoms in XYZ, got {len(atom_lines)}")
    symbols: list[str] = []
    coords: list[list[float]] = []
    for ln in atom_lines:
        parts = ln.split()
        symbols.append(parts[0].capitalize())
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return XYZGeometry(symbols=symbols, coords=np.array(coords, dtype=float), comment=comment)


def read_xyz_file(path: Path) -> XYZGeometry:
    return parse_xyz(path.read_text(encoding="utf-8"))


def parse_xtb_wbo(wbo_path: Path) -> dict[tuple[int, int], float]:
    """Parse xTB `wbo` file (1-indexed atom pairs -> 0-indexed Wiberg bond order map)."""
    orders: dict[tuple[int, int], float] = {}
    if not wbo_path.is_file():
        return orders
    for line in wbo_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 3:
            i, j, val = int(parts[0]) - 1, int(parts[1]) - 1, float(parts[2])
            pair = (min(i, j), max(i, j))
            orders[pair] = val
    return orders


def _covalent_bond_set(
    geom: XYZGeometry,
    atom_indices: range,
    scale: float = 1.25,
) -> set[tuple[int, int]]:
    bonds: set[tuple[int, int]] = set()
    idxs = list(atom_indices)
    for pos_a, i in enumerate(idxs):
        ri = COVALENT_RADII.get(geom.symbols[i], 0.80)
        for j in idxs[pos_a + 1 :]:
            rj = COVALENT_RADII.get(geom.symbols[j], 0.80)
            dist = float(np.linalg.norm(geom.coords[i] - geom.coords[j]))
            if dist <= scale * (ri + rj):
                bonds.add((i, j))
    return bonds


def verify_host_guest_topology(
    pre_geom: XYZGeometry,
    post_geom: XYZGeometry,
    n_host_atoms: int,
    guest_name: str = "CO2",
    wbo_map: dict[tuple[int, int], float] | None = None,
    covalent_scale: float = 1.25,
    wbo_chemisorption_threshold: float = 0.35,
    co2_min_angle_deg: float = 155.0,
    co2_max_bond_ang: float = 1.25,
) -> TopologyReport:
    """
    Compare pre- vs. post-optimization 3D geometry of a Host + Guest complex.
    Automatically rejects covalent adduct formation (unintended chemisorption),
    significant CO2 bending/activation, or host bond rearrangement/fragmentation.
    """
    report = TopologyReport(passed=True)
    if pre_geom.n_atoms != post_geom.n_atoms or pre_geom.symbols != post_geom.symbols:
        report.passed = False
        report.host_rearranged = True
        report.reasons.append("atom_ordering_or_count_mismatch")
        return report

    n_total = post_geom.n_atoms
    host_range = range(0, n_host_atoms)
    guest_range = range(n_host_atoms, n_total)

    # 1. Host internal covalent connectivity preservation
    pre_host_bonds = _covalent_bond_set(pre_geom, host_range, scale=covalent_scale)
    post_host_bonds = _covalent_bond_set(post_geom, host_range, scale=covalent_scale)
    broken = sorted(pre_host_bonds - post_host_bonds)
    formed = sorted(post_host_bonds - pre_host_bonds)
    if broken or formed:
        report.host_rearranged = True
        report.broken_host_bonds = broken
        report.formed_host_bonds = formed
        report.reasons.append(f"host_covalent_rearrangement(broken={len(broken)},formed={len(formed)})")

    # 2. Intermolecular Host-Guest distance & covalent bond / WBO check
    min_dist = math.inf
    for i in host_range:
        ri = COVALENT_RADII.get(post_geom.symbols[i], 0.80)
        for j in guest_range:
            rj = COVALENT_RADII.get(post_geom.symbols[j], 0.80)
            dist = float(np.linalg.norm(post_geom.coords[i] - post_geom.coords[j]))
            if dist < min_dist:
                min_dist = dist
            if dist <= covalent_scale * (ri + rj):
                report.formed_intermolecular_bonds.append((i, j, round(dist, 4)))
                report.chemisorbed = True
    if min_dist < math.inf:
        report.min_host_guest_dist_ang = min_dist

    if report.formed_intermolecular_bonds:
        report.reasons.append(
            f"covalent_host_guest_bond_formed(count={len(report.formed_intermolecular_bonds)},min_d={min_dist:.2f}A)"
        )

    if wbo_map:
        max_inter_wbo = 0.0
        for (i, j), val in wbo_map.items():
            if (i < n_host_atoms <= j) or (j < n_host_atoms <= i):
                if val > max_inter_wbo:
                    max_inter_wbo = val
        report.max_intermolecular_wbo = max_inter_wbo
        if max_inter_wbo >= wbo_chemisorption_threshold:
            report.chemisorbed = True
            report.reasons.append(
                f"high_intermolecular_wbo:{max_inter_wbo:.3f}>={wbo_chemisorption_threshold}"
            )

    # 3. CO2 specific linearity & bond-length activation check
    if guest_name.upper() == "CO2" and len(list(guest_range)) == 3:
        g_syms = [post_geom.symbols[idx] for idx in guest_range]
        g_idxs = list(guest_range)
        if g_syms.count("C") == 1 and g_syms.count("O") == 2:
            c_idx = g_idxs[g_syms.index("C")]
            o_idxs = [idx for idx, s in zip(g_idxs, g_syms) if s == "O"]
            v1 = post_geom.coords[o_idxs[0]] - post_geom.coords[c_idx]
            v2 = post_geom.coords[o_idxs[1]] - post_geom.coords[c_idx]
            d1 = float(np.linalg.norm(v1))
            d2 = float(np.linalg.norm(v2))
            cos_theta = float(np.clip(np.dot(v1, v2) / max(d1 * d2, 1e-12), -1.0, 1.0))
            angle_deg = math.degrees(math.acos(cos_theta))
            report.co2_angle_deg = angle_deg
            report.co2_max_co_bond_ang = max(d1, d2)

            if angle_deg < co2_min_angle_deg:
                report.chemisorbed = True
                report.reasons.append(
                    f"co2_bent_chemisorption_activation:{angle_deg:.1f}deg<{co2_min_angle_deg}deg"
                )
            if max(d1, d2) > co2_max_bond_ang:
                report.guest_dissociated = True
                report.chemisorbed = True
                report.reasons.append(
                    f"co2_bond_elongated:{max(d1, d2):.3f}A>{co2_max_bond_ang}A"
                )

    report.passed = not (report.chemisorbed or report.host_rearranged or report.guest_dissociated)
    return report
