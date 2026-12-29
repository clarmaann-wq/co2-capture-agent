"""Real 3D geometry topology verification tests: physisorption vs covalent CO2 chemisorption."""

import numpy as np

from backend.simulation.topology import XYZGeometry, verify_host_guest_topology


def _make_acetone_co2_complex(co2_c_pos: list[float], co2_angle_deg: float = 180.0, co_len: float = 1.16) -> XYZGeometry:
    # Minimal 4-heavy-atom acetone skeleton + linear/bent CO2
    symbols = ["C", "C", "C", "O", "C", "O", "O"]
    host = np.array(
        [
            [0.0, 0.0, 0.0],
            [-1.3, -0.75, 0.0],
            [1.3, -0.75, 0.0],
            [0.0, 1.22, 0.0],
        ],
        dtype=float,
    )
    c_pos = np.array(co2_c_pos, dtype=float)
    half_rad = np.radians(co2_angle_deg / 2.0)
    o1 = c_pos + np.array([co_len * np.sin(half_rad), co_len * np.cos(half_rad), 0.0])
    o2 = c_pos + np.array([-co_len * np.sin(half_rad), co_len * np.cos(half_rad), 0.0])
    coords = np.vstack([host, c_pos, o1, o2])
    return XYZGeometry(symbols=symbols, coords=coords)


def test_clean_noncovalent_physisorption_passes():
    pre = _make_acetone_co2_complex([0.0, 4.10, 0.0], co2_angle_deg=180.0)
    post = _make_acetone_co2_complex([0.0, 3.95, 0.0], co2_angle_deg=177.5)
    report = verify_host_guest_topology(pre, post, n_host_atoms=4, guest_name="CO2", wbo_map={(3, 4): 0.04})
    assert report.passed
    assert not report.chemisorbed
    assert report.co2_angle_deg is not None and report.co2_angle_deg > 175.0


def test_covalent_adduct_and_bent_co2_flagged_as_chemisorption():
    pre = _make_acetone_co2_complex([0.0, 4.10, 0.0], co2_angle_deg=180.0)
    # CO2 carbon covalently bound to carbonyl oxygen (distance = 1.42 A) and bent to 132 deg (carbonate-like)
    post = _make_acetone_co2_complex([0.0, 2.64, 0.0], co2_angle_deg=132.0, co_len=1.28)
    report = verify_host_guest_topology(pre, post, n_host_atoms=4, guest_name="CO2", wbo_map={(3, 4): 0.88})
    assert not report.passed
    assert report.chemisorbed
    assert report.formed_intermolecular_bonds
    assert any("co2_bent_chemisorption_activation" in r for r in report.reasons)
    assert any("high_intermolecular_wbo" in r for r in report.reasons)
