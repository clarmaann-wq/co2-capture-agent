"""Real WSL2 Tier 1 GFN2-xTB + CREST integration tests (never mocked)."""

from pathlib import Path

import pytest

from backend.config import get_settings
from backend.simulation.runner import resolve_executable
from backend.simulation.xtb_crest import run_xtb_host_guest

HAS_XTB = resolve_executable(get_settings().xtb_bin) is not None


@pytest.mark.tier1
@pytest.mark.skipif(not HAS_XTB, reason="Real GFN2-xTB binary required (run inside WSL2 'co2-capture' env)")
def test_real_xtb_acetone_co2_physisorption(tmp_path: Path):
    res = run_xtb_host_guest(
        host_smiles="CC(=O)C",
        guest_smiles="O=C=O",
        work_dir=tmp_path / "acetone_co2",
        guest_name="CO2",
        max_poses=3,
        use_crest=False,
    )
    assert res.converged, res.error_detail
    assert not res.chemisorbed
    assert res.binding_energy_kj_mol is not None
    # Physical CO2...acetone interaction is exothermic (~ -8 to -28 kJ/mol at GFN2-xTB)
    assert -35.0 < res.binding_energy_kj_mol < -2.0
    assert res.best_complex_xyz is not None and res.best_complex_xyz.is_file()
