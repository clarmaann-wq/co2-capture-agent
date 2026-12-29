"""Real WSL2 Tier 2A ORCA 6 + openCOSMO-RS + Psi4 SAPT0 integration tests (never mocked)."""

from pathlib import Path

import pytest

from backend.config import get_settings
from backend.regimes.base import MethodConfig, get_preset_operating_conditions
from backend.regimes.host_guest import HostGuestRegime
from backend.regimes.liquid_solvent import LiquidSolventRegime
from backend.simulation.runner import probe_physics_stack

STACK = probe_physics_stack(get_settings())
READY_HG = STACK["tier_readiness"]["tier1_xtb_crest"] and STACK["tier_readiness"]["tier2a_host_guest"]
READY_SOLV = STACK["tier_readiness"]["tier1_xtb_crest"] and STACK["tier_readiness"]["tier2a_liquid_solvent"]


@pytest.mark.tier2
@pytest.mark.skipif(not READY_HG, reason="Requires real xTB + ORCA 6 + Psi4 in WSL2")
def test_real_tier2a_host_guest_dme_co2(tmp_path: Path):
    regime = HostGuestRegime(get_settings())
    cond = get_preset_operating_conditions("post_combustion_flue")
    methods = MethodConfig(use_crest=False)

    t1 = regime.evaluate_tier1("COC", "LCGLNBHJVINOOE-UHFFFAOYSA-N", tmp_path / "t1", cond, methods)
    assert t1["converged"]

    t2 = regime.evaluate_tier2a("COC", "LCGLNBHJVINOOE-UHFFFAOYSA-N", tmp_path / "t2", cond, methods, tier1_data=t1)
    assert t2["converged"], t2.get("error_detail")
    assert not t2["chemisorbed"]
    assert -35.0 < t2["delta_e_co2_bsse_kj_mol"] < -3.0
    assert t2["sapt0"]["converged"]


@pytest.mark.tier2
@pytest.mark.skipif(not READY_SOLV, reason="Requires real xTB + ORCA 6 + opencosmorspy in WSL2")
def test_real_tier2a_liquid_solvent_propylene_carbonate(tmp_path: Path):
    regime = LiquidSolventRegime(get_settings())
    cond = get_preset_operating_conditions("pre_combustion_biogas")
    methods = MethodConfig(use_crest=False, max_conformers_cosmo=1, run_sapt_in_solvent_regime=False)

    t1 = regime.evaluate_tier1("CC1COC(=O)O1", "RUOJZAUFBMNUDX-UHFFFAOYSA-N", tmp_path / "t1", cond, methods)
    assert t1["converged"]

    t2 = regime.evaluate_tier2a("CC1COC(=O)O1", "RUOJZAUFBMNUDX-UHFFFAOYSA-N", tmp_path / "t2", cond, methods, tier1_data=t1)
    assert t2["converged"], t2.get("error_detail")
    assert t2["h_co2_abs_bar"] > 5.0
    assert t2["primary_selectivity"] > 2.0
