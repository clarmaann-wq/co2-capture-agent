"""Real RDKit + Joback Tier 0 guardrail tests (no mocking)."""

from backend.simulation.guardrails import evaluate_tier0
from benchmarks.run_benchmarks import load_baselines


def test_industrial_physical_solvents_pass_tier0():
    # Propylene carbonate, Triglyme, NMP, Dimethyl carbonate must pass physical solvent guardrails
    for smi in ("CC1COC(=O)O1", "COCCOCCOCCOC", "CN1CCCC1=O", "COC(=O)OC"):
        res = evaluate_tier0(smi, regime="liquid_solvent", operating_temp_k=298.15)
        assert res.passed, f"{smi} unexpectedly rejected: {res.rejection_reasons}"
        assert res.inchikey
        assert res.sa_score <= 4.5
        assert res.tb_k is not None and res.tb_k > 323.0


def test_chemisorption_motifs_are_rejected():
    # Monoethanolamine (primary amine), diethylamine (secondary amine), guanidine, isocyanate
    for smi in ("NCCO", "CCNCC", "NC(=N)N", "CCCCN=C=O"):
        res = evaluate_tier0(smi, regime="liquid_solvent")
        assert not res.passed
        assert any("chemisorption_motif" in r for r in res.rejection_reasons), res.rejection_reasons


def test_unstable_and_volatile_molecules_are_rejected():
    peroxide = evaluate_tier0("CCOOCC", regime="liquid_solvent")
    assert not peroxide.passed
    assert any("unstable_motif:peroxide" in r for r in peroxide.rejection_reasons)

    # Dimethyl ether (Tb ~ 249 K) is a gas at 298 K -> must fail liquid solvent volatility check
    dme = evaluate_tier0("COC", regime="liquid_solvent", operating_temp_k=298.15)
    assert not dme.passed
    assert any("too_volatile_tb" in r for r in dme.rejection_reasons)

    # Same small molecule is valid as a gas-phase host-guest screening probe
    dme_hg = evaluate_tier0("COC", regime="host_guest", operating_temp_k=298.15)
    assert dme_hg.passed


def test_user_blacklisted_smarts_blocks_esters():
    res = evaluate_tier0(
        "CCOC(=O)C",
        regime="liquid_solvent",
        guardrails={"blacklisted_smarts": ["C(=O)O[#6]"]},
    )
    assert not res.passed
    assert any("user_blacklisted_smarts" in r for r in res.rejection_reasons)


def test_benchmarks_yaml_loads_valid_smiles():
    baselines = load_baselines("liquid_solvent")
    assert len(baselines) >= 5
    for b in baselines:
        res = evaluate_tier0(b["smiles"], regime="liquid_solvent", guardrails={"enforce_liquid_window": False})
        assert res.canonical_smiles
        assert res.inchikey
