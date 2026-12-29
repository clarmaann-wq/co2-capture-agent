"""FastAPI control plane, SSE live event stream, mid-run steering API, and static frontend server."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.agent.loop import CampaignManager
from backend.config import Settings, get_settings
from backend.db.cache import PhysicsCache
from backend.db.repository import CampaignRepository
from backend.export.bundle import export_publication_bundle
from backend.regimes import (
    BudgetConfig,
    GAS_STREAM_PRESETS,
    GuardrailConfig,
    MethodConfig,
    OperatingConditions,
    REGIME_DISPLAY_NAMES,
    get_preset_operating_conditions,
)
from backend.simulation.runner import probe_physics_stack
from benchmarks.run_benchmarks import load_baselines


class CreateCampaignRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    regime: Literal["liquid_solvent", "host_guest"] = "liquid_solvent"
    description: str = ""
    preset: str | None = "pre_combustion_biogas"
    operating_conditions: OperatingConditions | None = None
    guardrails: GuardrailConfig = Field(default_factory=GuardrailConfig)
    budgets: BudgetConfig = Field(default_factory=BudgetConfig)
    method_config: MethodConfig = Field(default_factory=MethodConfig)
    llm_provider: Literal["anthropic", "openai", "gemini"] | None = None
    llm_model: str | None = None
    seed_smiles: list[str] = Field(default_factory=list)
    auto_start: bool = False


class SteeringRequest(BaseModel):
    event_type: Literal[
        "guidance",
        "update_conditions",
        "update_guardrails",
        "blacklist_smarts",
        "update_budgets",
        "inject_smiles",
        "promote_tier2a",
        "promote_tier2b",
    ]
    payload: dict[str, Any]


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    repo = CampaignRepository(cfg.resolved_db_path)
    cache = PhysicsCache(cfg.resolved_db_path, cfg.resolved_cache_dir)
    manager = CampaignManager(repo=repo, cache=cache, settings=cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        recovered = repo.recover_interrupted_runs()
        if recovered:
            print(f"[startup] Recovered {recovered} interrupted campaign(s) into 'paused' state.")
        yield

    app = FastAPI(
        title="Autonomous Physical CO2 Capture Discovery Agent",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.repo = repo
    app.state.cache = cache
    app.state.manager = manager

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000", "http://localhost:8000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "db": str(cfg.resolved_db_path)}

    @app.get("/api/doctor")
    def doctor() -> dict[str, Any]:
        return {
            "physics_stack": probe_physics_stack(cfg),
            "cache": cache.stats(),
            "regimes": REGIME_DISPLAY_NAMES,
            "presets": GAS_STREAM_PRESETS,
            "default_llm": {"provider": cfg.llm_provider, "model": cfg.llm_model},
        }

    @app.get("/api/benchmarks")
    def get_benchmarks(regime: str | None = Query(default=None)) -> dict[str, Any]:
        return {"baselines": load_baselines(regime)}

    @app.get("/api/campaigns")
    def list_campaigns() -> dict[str, Any]:
        campaigns = repo.list_campaigns()
        for c in campaigns:
            c["is_active"] = manager.is_active(c["id"])
        return {"campaigns": campaigns}

    @app.post("/api/campaigns")
    def create_campaign(req: CreateCampaignRequest) -> dict[str, Any]:
        if req.operating_conditions is not None:
            cond = req.operating_conditions
        elif req.preset:
            cond = get_preset_operating_conditions(req.preset)
        else:
            cond = OperatingConditions()

        llm_cfg = {
            "provider": req.llm_provider or cfg.llm_provider,
            "model": req.llm_model or cfg.llm_model,
        }
        campaign = repo.create_campaign(
            name=req.name,
            regime=req.regime,
            description=req.description,
            operating_conditions=cond.model_dump(),
            guardrails=req.guardrails.model_dump(),
            budgets=req.budgets.model_dump(),
            method_config=req.method_config.model_dump(),
            llm_config=llm_cfg,
        )
        if req.auto_start:
            manager.start_campaign(campaign["id"], seed_smiles=req.seed_smiles)
            campaign["is_active"] = True
        else:
            campaign["is_active"] = False
        return {"campaign": campaign}

    @app.get("/api/campaigns/{campaign_id}")
    def get_campaign_detail(campaign_id: str) -> dict[str, Any]:
        campaign = repo.get_campaign(campaign_id)
        if not campaign:
            raise HTTPException(status_code=404, detail="Campaign not found")
        campaign["is_active"] = manager.is_active(campaign_id)
        return {
            "campaign": campaign,
            "iterations": repo.list_iterations(campaign_id),
            "hypotheses": repo.list_hypotheses(campaign_id),
            "molecules": repo.list_molecules(campaign_id),
            "steering_events": repo.list_steering_events(campaign_id),
        }

    @app.post("/api/campaigns/{campaign_id}/start")
    @app.post("/api/campaigns/{campaign_id}/resume")
    def start_or_resume_campaign(campaign_id: str) -> dict[str, Any]:
        campaign = repo.get_campaign(campaign_id)
        if not campaign:
            raise HTTPException(status_code=404, detail="Campaign not found")
        started = manager.start_campaign(campaign_id)
        return {"campaign_id": campaign_id, "started": started}

    @app.post("/api/campaigns/{campaign_id}/pause")
    def pause_campaign(campaign_id: str) -> dict[str, Any]:
        if not repo.get_campaign(campaign_id):
            raise HTTPException(status_code=404, detail="Campaign not found")
        signaled = manager.pause_campaign(campaign_id)
        if not signaled:
            repo.update_campaign(campaign_id, status="paused")
        return {"campaign_id": campaign_id, "pause_signaled": True}

    @app.post("/api/campaigns/{campaign_id}/stop")
    def stop_campaign(campaign_id: str) -> dict[str, Any]:
        if not repo.get_campaign(campaign_id):
            raise HTTPException(status_code=404, detail="Campaign not found")
        signaled = manager.stop_campaign(campaign_id)
        if not signaled:
            repo.update_campaign(campaign_id, status="stopped", stop_reason="user_stopped")
        return {"campaign_id": campaign_id, "stop_signaled": True}

    @app.post("/api/campaigns/{campaign_id}/steer")
    def steer_campaign(campaign_id: str, req: SteeringRequest) -> dict[str, Any]:
        if not repo.get_campaign(campaign_id):
            raise HTTPException(status_code=404, detail="Campaign not found")
        sid = repo.add_steering_event(campaign_id, req.event_type, req.payload)
        repo.emit_event(
            campaign_id,
            "steering_queued",
            f"Queued steering action '{req.event_type}' for next checkpoint.",
            payload=req.payload,
        )
        return {"steering_event_id": sid, "queued": True}

    @app.get("/api/campaigns/{campaign_id}/events")
    def get_events(campaign_id: str, after_id: int = 0, limit: int = 200) -> dict[str, Any]:
        if not repo.get_campaign(campaign_id):
            raise HTTPException(status_code=404, detail="Campaign not found")
        return {"events": repo.list_events(campaign_id, after_id=after_id, limit=limit)}

    @app.get("/api/campaigns/{campaign_id}/stream")
    async def stream_events(campaign_id: str, after_id: int = 0):
        if not repo.get_campaign(campaign_id):
            raise HTTPException(status_code=404, detail="Campaign not found")

        async def event_gen():
            last_id = after_id
            while True:
                events = repo.list_events(campaign_id, after_id=last_id, limit=50)
                for ev in events:
                    last_id = ev["id"]
                    yield f"id: {ev['id']}\nevent: {ev['event_type']}\ndata: {json.dumps(ev)}\n\n"
                await asyncio.sleep(1.0)

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.get("/api/campaigns/{campaign_id}/molecules/{molecule_id}/xyz", response_class=PlainTextResponse)
    def get_molecule_xyz(campaign_id: str, molecule_id: str) -> str:
        mol = repo.get_molecule(molecule_id)
        if not mol or mol["campaign_id"] != campaign_id:
            raise HTTPException(status_code=404, detail="Molecule not found")

        props = mol.get("properties", {})
        for candidate_path in (
            (props.get("tier2a") or {}).get("optimized_complex_xyz"),
            (props.get("tier2a") or {}).get("best_co2_complex_xyz"),
            (props.get("tier1") or {}).get("best_co2_complex_xyz"),
            (props.get("tier1") or {}).get("monomer_xyz"),
        ):
            if candidate_path and Path(candidate_path).is_file():
                return Path(candidate_path).read_text(encoding="utf-8")

        # Fallback: clean RDKit 3D conformer of the candidate molecule for immediate visualization
        from backend.simulation.xtb_crest import smiles_to_xyz_geometry

        geom = smiles_to_xyz_geometry(mol["canonical_smiles"])
        return geom.to_xyz_string()

    @app.post("/api/campaigns/{campaign_id}/export")
    def export_campaign(campaign_id: str) -> dict[str, Any]:
        if not repo.get_campaign(campaign_id):
            raise HTTPException(status_code=404, detail="Campaign not found")
        out_dir = cfg.resolved_outputs_dir / campaign_id / "publication_bundle"
        bundle_dir = export_publication_bundle(repo, campaign_id, out_dir, settings=cfg)
        report_md = (bundle_dir / "report.md").read_text(encoding="utf-8")
        return {
            "bundle_dir": str(bundle_dir),
            "files": sorted(p.name for p in bundle_dir.iterdir()),
            "report_markdown": report_md,
        }

    # Serve production React build automatically when `frontend/dist` exists
    dist_dir = cfg.project_root / "frontend" / "dist"
    if dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return app


app = create_app()
