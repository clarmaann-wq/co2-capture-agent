"""Tests for SQLite ledger, crash recovery, cross-campaign InChIKey cache, Pareto/surrogate, export & API."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.agent.optimizer import compute_hypervolume, compute_pareto_ranks, select_tier2_candidates
from backend.config import Settings
from backend.db.cache import PhysicsCache, stable_hash
from backend.db.repository import CampaignRepository
from backend.export.bundle import export_publication_bundle
from backend.main import create_app
from backend.regimes import BudgetConfig, GuardrailConfig, MethodConfig, get_preset_operating_conditions


def test_sqlite_repository_crash_recovery_and_cross_campaign_cache(tmp_path: Path):
    db_path = tmp_path / "test.db"
    cache_dir = tmp_path / "cache"
    repo = CampaignRepository(db_path)
    cache = PhysicsCache(db_path, cache_dir)

    cond = get_preset_operating_conditions("pre_combustion_biogas").model_dump()
    c1 = repo.create_campaign(
        name="Campaign 1",
        regime="liquid_solvent",
        operating_conditions=cond,
        guardrails=GuardrailConfig().model_dump(),
        budgets=BudgetConfig().model_dump(),
        method_config=MethodConfig().model_dump(),
        llm_config={"provider": "anthropic", "model": "claude-sonnet-4-5-20250929"},
    )
    repo.update_campaign(c1["id"], status="running")

    # Simulate unexpected process restart recovery
    recovered = repo.recover_interrupted_runs()
    assert recovered == 1
    assert repo.get_campaign(c1["id"])["status"] == "paused"

    # Cross-campaign InChIKey cache roundtrip with artifact persistence
    src_art = tmp_path / "run_art"
    src_art.mkdir()
    (src_art / "cosmo.orcacosmo").write_text("dummy surface data", encoding="utf-8")
    mh = stable_hash({"method": "BP86 def2-TZVP"})
    rh = stable_hash({"regime": "liquid_solvent"})

    cache.put(
        inchikey="RUOJZAUFBMNUDX-UHFFFAOYSA-N",
        tier="tier2a",
        engine="orca_cosmo_psi4",
        method_spec_hash=mh,
        regime_config_hash=rh,
        metrics={"h_co2_abs_bar": 84.2, "primary_selectivity": 31.5},
        software_versions={"orca": "6.0.1"},
        source_artifact_dir=src_art,
    )
    hit = cache.get("RUOJZAUFBMNUDX-UHFFFAOYSA-N", "tier2a", "orca_cosmo_psi4", mh, rh)
    assert hit is not None
    assert hit.metrics["h_co2_abs_bar"] == 84.2
    assert hit.artifact_dir is not None and (Path(hit.artifact_dir) / "cosmo.orcacosmo").is_file()


def test_pareto_and_hypervolume():
    items = [
        {"id": "m1", "canonical_smiles": "CC1COC(=O)O1", "objectives": {"a": 0.9, "b": 0.8}, "properties": {}},
        {"id": "m2", "canonical_smiles": "COCCOCCOC", "objectives": {"a": 0.5, "b": 0.95}, "properties": {}},
        {"id": "m3", "canonical_smiles": "COC(=O)OC", "objectives": {"a": 0.4, "b": 0.4}, "properties": {}},
    ]
    ranks = compute_pareto_ranks(items, ["a", "b"])
    assert ranks["m1"][0] == 1 and not ranks["m1"][1]
    assert ranks["m2"][0] == 1 and not ranks["m2"][1]
    assert ranks["m3"][0] == 2 and ranks["m3"][1]

    hv = compute_hypervolume([[0.9, 0.8], [0.5, 0.95]])
    # Exact 2D HV: 0.9*0.8 + 0.5*(0.95-0.8) = 0.72 + 0.075 = 0.795
    assert abs(hv - 0.795) < 1e-6


def test_surrogate_selection_with_rdkit():
    history = [
        {"id": f"h{i}", "canonical_smiles": smi, "composite_score": sc, "properties": {}}
        for i, (smi, sc) in enumerate(
            [("CC1COC(=O)O1", 0.82), ("COCCOCCOC", 0.78), ("CN1CCCC1=O", 0.74), ("O=S1(=O)CCCC1", 0.70)]
        )
    ]
    pool = [
        {"id": "p1", "canonical_smiles": "CC1COC(=O)O1", "composite_score": 0.65, "properties": {}},
        {"id": "p2", "canonical_smiles": "FC(F)(F)COCCOC", "composite_score": 0.72, "properties": {}},
        {"id": "p3", "canonical_smiles": "O=S1(=O)CCC(F)C1", "composite_score": 0.75, "properties": {}},
    ]
    picked = select_tier2_candidates(pool, history, k=2)
    assert len(picked) == 2
    assert len({m["id"] for m, _ in picked}) == 2


def test_fastapi_control_plane_endpoints(tmp_path: Path):
    cfg = Settings(
        data_dir=tmp_path,
        db_path=tmp_path / "api.db",
        outputs_dir=tmp_path / "outputs",
        cache_dir=tmp_path / "cache",
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        doc = client.get("/api/doctor")
        assert doc.status_code == 200
        assert doc.json()["physics_stack"]["engines"]["rdkit"]["available"] is True
        assert len(client.get("/api/benchmarks").json()["baselines"]) >= 6

        created = client.post(
            "/api/campaigns",
            json={"name": "API Smoke Campaign", "regime": "liquid_solvent", "preset": "pre_combustion_biogas"},
        )
        assert created.status_code == 200
        cid = created.json()["campaign"]["id"]

        st = client.post(
            f"/api/campaigns/{cid}/steer",
            json={"event_type": "guidance", "payload": {"text": "Try cyclic sulfones"}},
        )
        assert st.status_code == 200 and st.json()["queued"] is True

        detail = client.get(f"/api/campaigns/{cid}")
        assert detail.status_code == 200
        assert len(detail.json()["steering_events"]) == 1


def test_xyz_endpoint_and_publication_export_with_rdkit(tmp_path: Path):
    cfg = Settings(
        data_dir=tmp_path,
        db_path=tmp_path / "export.db",
        outputs_dir=tmp_path / "outputs",
        cache_dir=tmp_path / "cache",
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        created = client.post(
            "/api/campaigns",
            json={"name": "Export Campaign", "regime": "liquid_solvent", "preset": "pre_combustion_biogas"},
        )
        cid = created.json()["campaign"]["id"]
        repo: CampaignRepository = app.state.repo
        mol, _ = repo.upsert_molecule(
            campaign_id=cid,
            smiles="CC1COC(=O)O1",
            canonical_smiles="CC1COC(=O)O1",
            inchikey="RUOJZAUFBMNUDX-UHFFFAOYSA-N",
            name="Propylene Carbonate",
            is_baseline=True,
            status="tier0_passed",
            properties={"tier0": {"sa_score": 2.1, "molecular_weight": 102.09}},
        )
        xyz = client.get(f"/api/campaigns/{cid}/molecules/{mol['id']}/xyz")
        assert xyz.status_code == 200
        assert len(xyz.text.splitlines()) >= 14

        bundle = export_publication_bundle(repo, cid, tmp_path / "export_out", settings=cfg)
        for expected in ("protocol.yaml", "candidates.csv", "pareto_structures.sdf", "report.md", "report.tex"):
            assert (bundle / expected).is_file()
