"""Semi-autonomous multi-fidelity campaign orchestrator with pause/resume, steering, caching, and budgets."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.agent.llm import LLMClient
from backend.agent.memory import build_episodic_memory
from backend.agent.optimizer import compute_hypervolume, compute_pareto_ranks, select_tier2_candidates
from backend.agent.prompts import (
    IterationProposalBatch,
    IterationReflection,
    SYSTEM_PROMPT,
    build_proposal_prompt,
    build_reflection_prompt,
)
from backend.config import Settings, get_settings
from backend.db.cache import PhysicsCache, stable_hash
from backend.db.repository import CampaignRepository
from backend.regimes import (
    BudgetConfig,
    GuardrailConfig,
    MethodConfig,
    OperatingConditions,
    get_regime,
)
from backend.simulation.runner import probe_physics_stack
from benchmarks.run_benchmarks import load_baselines


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CampaignRunner:
    """Runs or resumes a single discovery campaign synchronously or inside a managed worker thread."""

    def __init__(
        self,
        campaign_id: str,
        repo: CampaignRepository,
        cache: PhysicsCache,
        settings: Settings | None = None,
        pause_event: threading.Event | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.campaign_id = campaign_id
        self.repo = repo
        self.cache = cache
        self.settings = settings or get_settings()
        self.pause_event = pause_event or threading.Event()
        self.stop_event = stop_event or threading.Event()
        self._guidance_history: list[str] = []
        self._manual_tier2a_ids: set[str] = set()
        self._manual_tier2b_ids: set[str] = set()
        self._manual_smiles_queue: list[tuple[str, str]] = []
        self._software_versions = {
            k: str(v.get("version") or "unknown")
            for k, v in probe_physics_stack(self.settings)["engines"].items()
            if v.get("available")
        }

    def _emit(self, event_type: str, message: str, level: str = "info", payload: dict[str, Any] | None = None) -> None:
        self.repo.emit_event(self.campaign_id, event_type, message, level=level, payload=payload)

    def _should_halt(self) -> bool:
        return self.pause_event.is_set() or self.stop_event.is_set()

    def _apply_pending_steering(self, campaign: dict[str, Any], iter_num: int) -> dict[str, Any]:
        events = self.repo.consume_pending_steering(self.campaign_id, iter_num)
        if not events:
            return campaign

        op = dict(campaign["operating_conditions"])
        gr = dict(campaign["guardrails"])
        bg = dict(campaign["budgets"])

        for ev in events:
            etype = ev["event_type"]
            payload = ev["payload"]
            if etype == "guidance":
                text = str(payload.get("text", "")).strip()
                if text:
                    self._guidance_history.append(text)
                    self._emit("steering_applied", f"Applied chemical guidance: {text}")
            elif etype == "update_conditions":
                op.update(payload)
                self._emit("steering_applied", f"Updated operating conditions: {payload}")
            elif etype == "update_guardrails":
                if "sweet_spot" in payload and isinstance(payload["sweet_spot"], dict):
                    merged_ss = {**gr.get("sweet_spot", {}), **payload["sweet_spot"]}
                    payload = {**payload, "sweet_spot": merged_ss}
                gr.update(payload)
                self._emit("steering_applied", f"Updated guardrails/sweet-spot: {payload}")
            elif etype == "blacklist_smarts":
                smarts_list = payload.get("smarts", [])
                if isinstance(smarts_list, str):
                    smarts_list = [smarts_list]
                existing = set(gr.get("blacklisted_smarts", []))
                existing.update(smarts_list)
                gr["blacklisted_smarts"] = sorted(existing)
                self._emit("steering_applied", f"Blacklisted SMARTS: {smarts_list}")
            elif etype == "update_budgets":
                bg.update(payload)
                self._emit("steering_applied", f"Updated campaign budgets: {payload}")
            elif etype == "inject_smiles":
                for item in payload.get("molecules", []):
                    if isinstance(item, str):
                        self._manual_smiles_queue.append((item, "User-Injected"))
                    elif isinstance(item, dict) and item.get("smiles"):
                        self._manual_smiles_queue.append((item["smiles"], item.get("name", "User-Injected")))
                self._emit("steering_applied", f"Queued {len(self._manual_smiles_queue)} user SMILES.")
            elif etype == "promote_tier2a":
                mid = payload.get("molecule_id")
                if mid:
                    self._manual_tier2a_ids.add(str(mid))
                    self._emit("steering_applied", f"Queued manual Tier 2A promotion for {mid}")
            elif etype == "promote_tier2b":
                mid = payload.get("molecule_id")
                if mid:
                    self._manual_tier2b_ids.add(str(mid))
                    self._emit("steering_applied", f"Queued manual Tier 2B (OpenMM MD) promotion for {mid}")

        updated = self.repo.update_campaign(
            self.campaign_id,
            operating_conditions=op,
            guardrails=gr,
            budgets=bg,
        )
        return updated or campaign

    def _check_stop_budgets(self, campaign: dict[str, Any], started_monotonic: float) -> str | None:
        budgets = BudgetConfig(**campaign["budgets"])
        elapsed_h = (time.monotonic() - started_monotonic) / 3600.0
        if campaign["current_iteration"] >= budgets.max_iterations:
            return f"max_iterations_reached({budgets.max_iterations})"
        if elapsed_h >= budgets.max_wall_clock_hours:
            return f"max_wall_clock_hours_reached({budgets.max_wall_clock_hours}h)"
        if campaign["total_tier2_jobs"] >= budgets.max_tier2_jobs:
            return f"max_tier2_jobs_reached({budgets.max_tier2_jobs})"
        if campaign["total_llm_usd"] >= budgets.max_llm_usd:
            return f"max_llm_usd_reached(${budgets.max_llm_usd:.2f})"
        if campaign["plateau_counter"] >= budgets.hypervolume_plateau_iters:
            return f"pareto_hypervolume_plateau({budgets.hypervolume_plateau_iters}_iters)"
        return None

    def _recompute_pareto_and_hv(self, campaign: dict[str, Any]) -> float:
        regime = get_regime(campaign["regime"], self.settings)
        conditions = OperatingConditions(**campaign["operating_conditions"])
        guardrails = GuardrailConfig(**campaign["guardrails"])

        all_mols = self.repo.list_molecules(self.campaign_id)
        scored_items: list[dict[str, Any]] = []
        for mol in all_mols:
            if mol["status"] in ("rejected_tier0", "failed", "chemisorbed"):
                continue
            props = mol.get("properties", {})
            if not (props.get("tier1") or props.get("tier2a")):
                continue
            objs = regime.extract_objectives(props, conditions, guardrails)
            props["objectives"] = objs
            mol["objectives"] = objs
            scored_items.append(mol)

        ranks = compute_pareto_ranks(scored_items, regime.objective_names)
        pareto_pts: list[list[float]] = []

        for mol in scored_items:
            mid = mol["id"]
            if mid not in ranks:
                continue
            rank, dominated, comp = ranks[mid]
            self.repo.update_molecule(
                mid,
                pareto_rank=rank,
                pareto_dominated=dominated,
                composite_score=comp,
                properties=mol["properties"],
            )
            if rank == 1:
                objs = mol["properties"]["objectives"]
                pareto_pts.append([float(objs.get(k, 0.0)) for k in regime.objective_names])

        return compute_hypervolume(pareto_pts)

    def _run_cached_tier(
        self,
        mol: dict[str, Any],
        tier: str,
        engine_name: str,
        regime_cfg_hash: str,
        method_hash: str,
        eval_fn,
    ) -> dict[str, Any]:
        """Execute a real Tier 1 / Tier 2A / Tier 2B calculation with cross-campaign InChIKey caching."""
        inchikey = mol["inchikey"]
        work_dir = (
            self.settings.resolved_outputs_dir
            / self.campaign_id
            / f"mol_{inchikey[:14]}"
            / tier
        )
        work_dir.mkdir(parents=True, exist_ok=True)

        cached = self.cache.get(inchikey, tier, engine_name, method_hash, regime_cfg_hash)
        if cached is not None:
            eid = self.repo.create_evaluation(
                molecule_id=mol["id"],
                campaign_id=self.campaign_id,
                tier=tier,
                engine=engine_name,
                method_spec_hash=method_hash,
                regime_config_hash=regime_cfg_hash,
                artifact_dir=cached.artifact_dir,
                status="completed",
                cache_hit=True,
            )
            self.repo.complete_evaluation(
                eid,
                status="completed",
                metrics=cached.metrics,
                wall_seconds=0.0,
                artifact_dir=cached.artifact_dir,
            )
            self._emit("cache_hit", f"[{tier.upper()}] Cache hit for {mol['name'] or mol['canonical_smiles']} ({inchikey[:14]})")
            return cached.metrics

        eid = self.repo.create_evaluation(
            molecule_id=mol["id"],
            campaign_id=self.campaign_id,
            tier=tier,
            engine=engine_name,
            method_spec_hash=method_hash,
            regime_config_hash=regime_cfg_hash,
            artifact_dir=str(work_dir),
            status="running",
            cache_hit=False,
        )
        t0 = time.monotonic()
        try:
            metrics = eval_fn(work_dir)
            wall = round(time.monotonic() - t0, 2)
            converged = bool(metrics.get("converged", False))
            chemisorbed = bool(metrics.get("chemisorbed", False))

            if converged and not chemisorbed:
                self.repo.complete_evaluation(
                    eid,
                    status="completed",
                    metrics=metrics,
                    wall_seconds=wall,
                    artifact_dir=str(work_dir),
                )
                self.cache.put(
                    inchikey=inchikey,
                    tier=tier,
                    engine=engine_name,
                    method_spec_hash=method_hash,
                    regime_config_hash=regime_cfg_hash,
                    metrics=metrics,
                    software_versions=self._software_versions,
                    source_artifact_dir=work_dir,
                )
            else:
                self.repo.complete_evaluation(
                    eid,
                    status="chemisorbed" if chemisorbed else "failed",
                    metrics=metrics,
                    wall_seconds=wall,
                    artifact_dir=str(work_dir),
                    error_type=metrics.get("error_type"),
                    error_detail=str(metrics.get("error_detail") or "")[:600],
                )
            return metrics
        except Exception as exc:  # noqa: BLE001
            wall = round(time.monotonic() - t0, 2)
            self.repo.complete_evaluation(
                eid,
                status="failed",
                wall_seconds=wall,
                artifact_dir=str(work_dir),
                error_type=type(exc).__name__,
                error_detail=str(exc)[:600],
            )
            return {
                "converged": False,
                "chemisorbed": False,
                "error_type": type(exc).__name__,
                "error_detail": str(exc),
                "wall_seconds": wall,
            }

    def _evaluate_molecule_tier1(self, mol: dict[str, Any], campaign: dict[str, Any]) -> dict[str, Any]:
        regime = get_regime(campaign["regime"], self.settings)
        conditions = OperatingConditions(**campaign["operating_conditions"])
        methods = MethodConfig(**campaign["method_config"])

        regime_hash = stable_hash({"regime": regime.name, "competitor": conditions.primary_competitor})
        method_hash = stable_hash(
            {
                "tier1_method": methods.tier1_method,
                "use_crest": methods.use_crest,
                "crest_ewin": methods.crest_ewin_kcal,
                "max_conf": methods.max_conformers_cosmo,
            }
        )
        metrics = self._run_cached_tier(
            mol=mol,
            tier="tier1",
            engine_name="xtb_crest",
            regime_cfg_hash=regime_hash,
            method_hash=method_hash,
            eval_fn=lambda wd: regime.evaluate_tier1(
                mol["canonical_smiles"], mol["inchikey"], wd, conditions, methods
            ),
        )
        props = dict(mol.get("properties", {}))
        props["tier1"] = metrics
        if metrics.get("chemisorbed"):
            self.repo.update_molecule(
                mol["id"],
                highest_tier="tier1",
                status="chemisorbed",
                failure_reason=f"tier1_chemisorption:{metrics.get('error_detail', '')}",
                properties=props,
            )
        elif not metrics.get("converged"):
            self.repo.update_molecule(
                mol["id"],
                highest_tier="tier1",
                status="failed",
                failure_reason=f"tier1_{metrics.get('error_type', 'failed')}:{metrics.get('error_detail', '')}",
                properties=props,
            )
        else:
            self.repo.update_molecule(
                mol["id"],
                highest_tier="tier1",
                status="tier1_done",
                properties=props,
            )
        return metrics

    def _evaluate_molecule_tier2a(self, mol: dict[str, Any], campaign: dict[str, Any]) -> dict[str, Any]:
        regime = get_regime(campaign["regime"], self.settings)
        conditions = OperatingConditions(**campaign["operating_conditions"])
        methods = MethodConfig(**campaign["method_config"])

        regime_hash = stable_hash({"regime": regime.name, "conditions": conditions.model_dump()})
        method_hash = stable_hash(methods.model_dump())

        # Refresh molecule record so tier1_data is current
        fresh = self.repo.get_molecule(mol["id"]) or mol
        t1_data = fresh.get("properties", {}).get("tier1")

        self._emit("tier2_started", f"[Tier 2A] Running ORCA/COSMO-RS/Psi4 on {fresh['name'] or fresh['canonical_smiles']}")
        metrics = self._run_cached_tier(
            mol=fresh,
            tier="tier2a",
            engine_name="orca_cosmo_psi4",
            regime_cfg_hash=regime_hash,
            method_hash=method_hash,
            eval_fn=lambda wd: regime.evaluate_tier2a(
                fresh["canonical_smiles"], fresh["inchikey"], wd, conditions, methods, tier1_data=t1_data
            ),
        )
        props = dict(fresh.get("properties", {}))
        props["tier2a"] = metrics

        if metrics.get("chemisorbed"):
            self.repo.update_molecule(
                fresh["id"],
                highest_tier="tier2a",
                status="chemisorbed",
                failure_reason=f"tier2a_chemisorption:{metrics.get('error_detail', '')}",
                properties=props,
            )
        elif not metrics.get("converged"):
            self.repo.update_molecule(
                fresh["id"],
                highest_tier="tier2a",
                status="failed",
                failure_reason=f"tier2a_{metrics.get('error_type', 'failed')}:{metrics.get('error_detail', '')}",
                properties=props,
            )
        else:
            self.repo.update_molecule(
                fresh["id"],
                highest_tier="tier2a",
                status="tier2a_done",
                properties=props,
            )

        # Increment campaign Tier 2 job count
        c_now = self.repo.get_campaign(self.campaign_id)
        if c_now:
            self.repo.update_campaign(self.campaign_id, total_tier2_jobs=c_now["total_tier2_jobs"] + 1)
        return metrics

    def _evaluate_molecule_tier2b(self, mol: dict[str, Any], campaign: dict[str, Any]) -> dict[str, Any]:
        regime = get_regime(campaign["regime"], self.settings)
        conditions = OperatingConditions(**campaign["operating_conditions"])
        methods = MethodConfig(**campaign["method_config"])

        regime_hash = stable_hash({"regime": regime.name, "T": conditions.temperature_abs_k, "P": conditions.pressure_abs_bar})
        method_hash = stable_hash(
            {"n_mol": methods.openmm_n_solvent_molecules, "prod_ns": methods.openmm_prod_ns}
        )
        fresh = self.repo.get_molecule(mol["id"]) or mol
        self._emit("tier2b_started", f"[Tier 2B] Running OpenMM MD validation on {fresh['name'] or fresh['canonical_smiles']}")
        metrics = self._run_cached_tier(
            mol=fresh,
            tier="tier2b",
            engine_name="openmm_md",
            regime_cfg_hash=regime_hash,
            method_hash=method_hash,
            eval_fn=lambda wd: regime.evaluate_tier2b(
                fresh["canonical_smiles"], fresh["inchikey"], wd, conditions, methods
            ),
        )
        props = dict(fresh.get("properties", {}))
        props["tier2b"] = metrics
        if metrics.get("converged"):
            self.repo.update_molecule(fresh["id"], highest_tier="tier2b", status="tier2b_done", properties=props)
        else:
            self.repo.update_molecule(fresh["id"], properties=props)
        return metrics

    def _run_iteration_zero_baselines(self, campaign: dict[str, Any], seed_smiles: list[str] | None = None) -> None:
        """Seed Iteration 0 with industrial baselines + optional user seed SMILES."""
        existing = self.repo.list_molecules(self.campaign_id)
        if any(m["is_baseline"] for m in existing):
            return

        iter_id = self.repo.start_iteration(self.campaign_id, 0)
        self._emit("iteration_started", "Iteration 0: Evaluating industrial physical CO2 capture baselines.")
        conditions = OperatingConditions(**campaign["operating_conditions"])

        baseline_records: list[dict[str, Any]] = []
        from backend.simulation.guardrails import evaluate_tier0

        for b in load_baselines(campaign["regime"]):
            t0 = evaluate_tier0(
                b["smiles"],
                regime=campaign["regime"],
                operating_temp_k=conditions.temperature_abs_k,
                guardrails={"enforce_liquid_window": False},
            )
            mol_rec, _ = self.repo.upsert_molecule(
                campaign_id=self.campaign_id,
                smiles=b["smiles"],
                canonical_smiles=t0.canonical_smiles or b["smiles"],
                inchikey=t0.inchikey,
                iteration_id=iter_id,
                name=b["name"],
                source="baseline",
                is_baseline=True,
                status="tier0_passed",
                properties={"tier0": t0.to_dict(), "experimental": b.get("experimental", {})},
            )
            baseline_records.append(mol_rec)

        for idx, smi in enumerate(seed_smiles or []):
            t0 = evaluate_tier0(
                smi,
                regime=campaign["regime"],
                operating_temp_k=conditions.temperature_abs_k,
                guardrails=campaign["guardrails"],
            )
            if t0.passed:
                mol_rec, _ = self.repo.upsert_molecule(
                    campaign_id=self.campaign_id,
                    smiles=smi,
                    canonical_smiles=t0.canonical_smiles,
                    inchikey=t0.inchikey,
                    iteration_id=iter_id,
                    name=f"UserSeed-{idx + 1}",
                    source="user_seed",
                    is_baseline=False,
                    status="tier0_passed",
                    properties={"tier0": t0.to_dict()},
                )
                baseline_records.append(mol_rec)

        self.repo.update_iteration(
            iter_id,
            phase="tier1_baselines",
            proposals_count=len(baseline_records),
            tier0_passed_count=len(baseline_records),
        )

        # Tier 1 + Tier 2A on baselines (usually instant cache hits after first campaign!)
        t1_ok: list[dict[str, Any]] = []
        for mol in baseline_records:
            if self._should_halt():
                return
            m1 = self._evaluate_molecule_tier1(mol, campaign)
            if m1.get("converged") and not m1.get("chemisorbed"):
                t1_ok.append(mol)

        t2_ok = 0
        self.repo.update_iteration(iter_id, phase="tier2_baselines", tier1_completed_count=len(t1_ok))
        for mol in t1_ok:
            if self._should_halt():
                return
            m2 = self._evaluate_molecule_tier2a(mol, campaign)
            if m2.get("converged"):
                t2_ok += 1

        hv = self._recompute_pareto_and_hv(campaign)
        self.repo.update_campaign(self.campaign_id, best_hypervolume=hv)
        self.repo.update_iteration(
            iter_id,
            status="completed",
            phase="done",
            tier2_completed_count=t2_ok,
            hypervolume=hv,
            summary=f"Evaluated {len(baseline_records)} baselines ({t2_ok} converged at Tier 2A). Initial HV={hv:.4f}.",
            finished_at=_utc_now(),
        )
        self._emit("iteration_completed", f"Iteration 0 complete. Baseline hypervolume={hv:.4f}.")

    def run(self, seed_smiles: list[str] | None = None) -> dict[str, Any]:
        """Run or resume the campaign until a budget stop condition, pause, or stop signal."""
        started_monotonic = time.monotonic()
        campaign = self.repo.get_campaign(self.campaign_id)
        if not campaign:
            raise ValueError(f"Campaign '{self.campaign_id}' not found")

        self.repo.update_campaign(
            self.campaign_id,
            status="running",
            started_at=campaign.get("started_at") or _utc_now(),
        )
        self._emit("campaign_started", f"Campaign '{campaign['name']}' running ({campaign['regime']}).")

        # Load prior steering guidance if resuming
        for sev in self.repo.list_steering_events(self.campaign_id):
            if sev["event_type"] == "guidance" and sev["consumed"]:
                txt = str(sev["payload"].get("text", "")).strip()
                if txt and txt not in self._guidance_history:
                    self._guidance_history.append(txt)

        try:
            # Iteration 0: Industrial baselines
            self._run_iteration_zero_baselines(campaign, seed_smiles=seed_smiles)

            while not self._should_halt():
                campaign = self.repo.get_campaign(self.campaign_id)  # refresh
                assert campaign is not None

                stop_reason = self._check_stop_budgets(campaign, started_monotonic)
                if stop_reason:
                    self.repo.update_campaign(
                        self.campaign_id,
                        status="completed",
                        stop_reason=stop_reason,
                        finished_at=_utc_now(),
                    )
                    self._emit("campaign_completed", f"Campaign stopped cleanly: {stop_reason}")
                    break

                next_iter = max(1, int(campaign["current_iteration"]) + 1)
                campaign = self._apply_pending_steering(campaign, next_iter)
                iter_id = self.repo.start_iteration(self.campaign_id, next_iter)
                self._emit("iteration_started", f"Starting Iteration {next_iter}.")

                budgets = BudgetConfig(**campaign["budgets"])
                conditions = OperatingConditions(**campaign["operating_conditions"])
                llm_cfg = campaign["llm_config"]
                llm = LLMClient(
                    provider=llm_cfg.get("provider"),
                    model=llm_cfg.get("model"),
                    settings=self.settings,
                )

                # --- Step 1: LLM Hypothesis & Candidate Proposal ---
                self.repo.update_iteration(iter_id, phase="proposing")
                memory = build_episodic_memory(self.repo, self.campaign_id, self._guidance_history)
                user_prompt = build_proposal_prompt(
                    campaign=campaign,
                    iter_num=next_iter,
                    memory_summary=memory,
                    n_proposals=budgets.proposals_per_iteration,
                )
                batch, llm_resp = llm.generate_json(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    schema=IterationProposalBatch,
                )
                self.repo.log_llm_usage(
                    campaign_id=self.campaign_id,
                    iteration_id=iter_id,
                    provider=llm_resp.provider,
                    model=llm_resp.model,
                    purpose="proposal",
                    input_tokens=llm_resp.input_tokens,
                    output_tokens=llm_resp.output_tokens,
                    estimated_usd=llm_resp.estimated_usd,
                    latency_s=llm_resp.latency_s,
                )
                self._emit(
                    "llm_proposed",
                    f"Iteration {next_iter}: Proposed {len(batch.candidates)} molecules across {len(batch.hypotheses)} hypotheses (${llm_resp.estimated_usd:.4f}).",
                    payload={"summary": batch.iteration_summary},
                )

                # Store hypotheses
                hyp_ids: list[str] = []
                for hp in batch.hypotheses:
                    h_rec = self.repo.create_hypothesis(
                        campaign_id=self.campaign_id,
                        iteration_id=iter_id,
                        title=hp.title,
                        rationale=hp.rationale,
                        chemical_strategy=hp.chemical_strategy,
                        parent_hypothesis_id=hp.parent_hypothesis_id,
                    )
                    hyp_ids.append(h_rec["id"])

                # --- Step 2: Tier 0 Guardrails & Deduplication ---
                self.repo.update_iteration(iter_id, phase="tier0_guardrails")
                raw_candidates: list[tuple[str, str, str | None, str]] = []
                for cand in batch.candidates:
                    hid = hyp_ids[cand.hypothesis_index] if hyp_ids and cand.hypothesis_index < len(hyp_ids) else (hyp_ids[0] if hyp_ids else None)
                    raw_candidates.append((cand.smiles, cand.name, hid, "llm"))
                while self._manual_smiles_queue:
                    smi, nm = self._manual_smiles_queue.pop(0)
                    raw_candidates.append((smi, nm, None, "user_injected"))

                tier0_survivors: list[dict[str, Any]] = []
                from backend.simulation.guardrails import evaluate_tier0

                for smi, name, hid, src in raw_candidates:
                    t0 = evaluate_tier0(
                        smi,
                        regime=campaign["regime"],
                        operating_temp_k=conditions.temperature_abs_k,
                        guardrails=campaign["guardrails"],
                    )
                    if not t0.inchikey:
                        continue
                    mol_rec, created = self.repo.upsert_molecule(
                        campaign_id=self.campaign_id,
                        smiles=smi,
                        canonical_smiles=t0.canonical_smiles,
                        inchikey=t0.inchikey,
                        iteration_id=iter_id,
                        hypothesis_id=hid,
                        name=name,
                        source=src,
                        status="tier0_passed" if t0.passed else "rejected_tier0",
                        properties={"tier0": t0.to_dict()},
                        failure_reason=None if t0.passed else "; ".join(t0.rejection_reasons),
                    )
                    if created and t0.passed:
                        tier0_survivors.append(mol_rec)

                self.repo.update_iteration(
                    iter_id,
                    phase="tier1_xtb_crest",
                    proposals_count=len(raw_candidates),
                    tier0_passed_count=len(tier0_survivors),
                )
                self._emit(
                    "tier0_completed",
                    f"Tier 0 passed {len(tier0_survivors)}/{len(raw_candidates)} novel molecules.",
                )

                if self._should_halt():
                    break

                # --- Step 3: Tier 1 GFN2-xTB / CREST (concurrent worker pool) ---
                t1_survivors: list[dict[str, Any]] = []
                with ThreadPoolExecutor(max_workers=self.settings.tier1_concurrency) as pool:
                    future_map = {
                        pool.submit(self._evaluate_molecule_tier1, mol, campaign): mol
                        for mol in tier0_survivors
                    }
                    for fut in as_completed(future_map):
                        mol = future_map[fut]
                        res_t1 = fut.result()
                        if res_t1.get("converged") and not res_t1.get("chemisorbed"):
                            fresh = self.repo.get_molecule(mol["id"])
                            if fresh:
                                t1_survivors.append(fresh)

                self._recompute_pareto_and_hv(campaign)
                # Reload scored survivors
                t1_survivors = [
                    self.repo.get_molecule(m["id"]) or m for m in t1_survivors
                ]
                self.repo.update_iteration(
                    iter_id,
                    phase="surrogate_selection",
                    tier1_completed_count=len(t1_survivors),
                )
                self._emit("tier1_completed", f"Tier 1 converged {len(t1_survivors)}/{len(tier0_survivors)} candidates.")

                if self._should_halt():
                    break

                # --- Step 4: Surrogate/Bayesian Acquisition -> Tier 2A Promotion ---
                all_mols = self.repo.list_molecules(self.campaign_id)
                tier2_history = [m for m in all_mols if m["highest_tier"] in ("tier2a", "tier2b") and m["status"] in ("tier2a_done", "tier2b_done")]
                selected_pairs = select_tier2_candidates(
                    tier1_pool=t1_survivors,
                    tier2_history=tier2_history,
                    k=budgets.tier2_promote_per_iteration,
                )
                promote_queue: list[dict[str, Any]] = []
                seen_ids: set[str] = set()
                for mol, acq_val in selected_pairs:
                    self.repo.update_molecule(mol["id"], acquisition_score=acq_val)
                    promote_queue.append(mol)
                    seen_ids.add(mol["id"])

                # Include any user manually promoted Tier 2A molecules
                for mid in list(self._manual_tier2a_ids):
                    if mid not in seen_ids:
                        m_man = self.repo.get_molecule(mid)
                        if m_man:
                            promote_queue.append(m_man)
                            seen_ids.add(mid)
                    self._manual_tier2a_ids.discard(mid)

                self.repo.update_iteration(iter_id, phase="tier2a_orca_cosmo_psi4")
                t2_completed = 0
                for mol in promote_queue:
                    if self._should_halt():
                        break
                    c_budget = self.repo.get_campaign(self.campaign_id)
                    if c_budget and c_budget["total_tier2_jobs"] >= budgets.max_tier2_jobs:
                        self._emit("budget_warning", "Reached max_tier2_jobs budget mid-iteration.", level="warning")
                        break
                    m2 = self._evaluate_molecule_tier2a(mol, campaign)
                    if m2.get("converged"):
                        t2_completed += 1

                # Handle any user manually promoted Tier 2B (OpenMM MD) molecules
                for mid in list(self._manual_tier2b_ids):
                    if self._should_halt():
                        break
                    m_md = self.repo.get_molecule(mid)
                    if m_md:
                        self._evaluate_molecule_tier2b(m_md, campaign)
                    self._manual_tier2b_ids.discard(mid)

                # --- Step 5: Pareto Recompute, Hypervolume Plateau & LLM Reflection ---
                hv = self._recompute_pareto_and_hv(campaign)
                c_now = self.repo.get_campaign(self.campaign_id) or campaign
                prev_best = float(c_now["best_hypervolume"])
                if hv > prev_best + 1e-4:
                    self.repo.update_campaign(self.campaign_id, best_hypervolume=hv, plateau_counter=0)
                else:
                    self.repo.update_campaign(self.campaign_id, plateau_counter=int(c_now["plateau_counter"]) + 1)

                # Post-iteration LLM reflection
                self.repo.update_iteration(iter_id, phase="reflecting")
                iter_mols = [m for m in self.repo.list_molecules(self.campaign_id) if m["iteration_id"] == iter_id]
                active_hyps = [h for h in self.repo.list_hypotheses(self.campaign_id) if h["status"] == "active"]
                refl_dict: dict[str, Any] = {}
                if iter_mols:
                    try:
                        refl, refl_resp = llm.generate_json(
                            system_prompt=SYSTEM_PROMPT,
                            user_prompt=build_reflection_prompt(
                                campaign=campaign,
                                iter_num=next_iter,
                                new_results=[
                                    {
                                        "name": m["name"],
                                        "smiles": m["canonical_smiles"],
                                        "status": m["status"],
                                        "pareto_rank": m["pareto_rank"],
                                        "composite_score": m["composite_score"],
                                        "failure_reason": m["failure_reason"],
                                        "tier1": m["properties"].get("tier1"),
                                        "tier2a": m["properties"].get("tier2a"),
                                    }
                                    for m in iter_mols
                                ],
                                active_hypotheses=active_hyps,
                            ),
                            schema=IterationReflection,
                            temperature=0.2,
                        )
                        self.repo.log_llm_usage(
                            campaign_id=self.campaign_id,
                            iteration_id=iter_id,
                            provider=refl_resp.provider,
                            model=refl_resp.model,
                            purpose="reflection",
                            input_tokens=refl_resp.input_tokens,
                            output_tokens=refl_resp.output_tokens,
                            estimated_usd=refl_resp.estimated_usd,
                            latency_s=refl_resp.latency_s,
                        )
                        refl_dict = refl.model_dump()
                        for hu in refl.hypothesis_updates:
                            self.repo.update_hypothesis(hu.hypothesis_id, hu.status, hu.outcome_notes)
                    except Exception as exc:  # noqa: BLE001
                        self._emit("reflection_warning", f"Reflection step skipped: {exc}", level="warning")

                self.repo.update_iteration(
                    iter_id,
                    status="completed",
                    phase="done",
                    tier2_completed_count=t2_completed,
                    hypervolume=hv,
                    summary=batch.iteration_summary,
                    llm_analysis=refl_dict,
                    finished_at=_utc_now(),
                )
                self._emit(
                    "iteration_completed",
                    f"Iteration {next_iter} finished: {t2_completed} Tier 2A converged, HV={hv:.4f}.",
                    payload={"hypervolume": hv},
                )

            # Optional Tier 2B OpenMM MD on final Pareto champions if configured
            final_c = self.repo.get_campaign(self.campaign_id)
            if final_c and final_c["status"] == "completed" and BudgetConfig(**final_c["budgets"]).run_tier2b_on_champions:
                champions = [
                    m for m in self.repo.list_molecules(self.campaign_id)
                    if m["pareto_rank"] == 1 and not m["is_baseline"] and m["highest_tier"] == "tier2a"
                ][:2]
                for champ in champions:
                    self._evaluate_molecule_tier2b(champ, final_c)

            if self.pause_event.is_set():
                self.repo.update_campaign(self.campaign_id, status="paused")
                self._emit("campaign_paused", "Campaign paused safely at checkpoint.")
            elif self.stop_event.is_set():
                self.repo.update_campaign(self.campaign_id, status="stopped", stop_reason="user_stopped", finished_at=_utc_now())
                self._emit("campaign_stopped", "Campaign stopped by user.")

        except Exception as exc:  # noqa: BLE001
            self.repo.update_campaign(self.campaign_id, status="failed", stop_reason=f"error:{exc}")
            self._emit("campaign_failed", f"Campaign encountered an error: {exc}", level="error")
            raise

        return self.repo.get_campaign(self.campaign_id) or campaign


class CampaignManager:
    """Tracks live background campaign runner threads for pause/resume/stop control from FastAPI."""

    def __init__(self, repo: CampaignRepository, cache: PhysicsCache, settings: Settings | None = None) -> None:
        self.repo = repo
        self.cache = cache
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._threads: dict[str, threading.Thread] = {}
        self._pause_events: dict[str, threading.Event] = {}
        self._stop_events: dict[str, threading.Event] = {}

    def start_campaign(self, campaign_id: str, seed_smiles: list[str] | None = None) -> bool:
        with self._lock:
            existing = self._threads.get(campaign_id)
            if existing and existing.is_alive():
                return False
            pause_ev = threading.Event()
            stop_ev = threading.Event()
            self._pause_events[campaign_id] = pause_ev
            self._stop_events[campaign_id] = stop_ev

            runner = CampaignRunner(
                campaign_id=campaign_id,
                repo=self.repo,
                cache=self.cache,
                settings=self.settings,
                pause_event=pause_ev,
                stop_event=stop_ev,
            )
            t = threading.Thread(
                target=runner.run,
                kwargs={"seed_smiles": seed_smiles},
                name=f"campaign-{campaign_id}",
                daemon=True,
            )
            self._threads[campaign_id] = t
            t.start()
            return True

    def pause_campaign(self, campaign_id: str) -> bool:
        with self._lock:
            ev = self._pause_events.get(campaign_id)
            if ev:
                ev.set()
                self.repo.emit_event(campaign_id, "pause_requested", "Pause requested; halting after active step.")
                return True
            return False

    def stop_campaign(self, campaign_id: str) -> bool:
        with self._lock:
            ev = self._stop_events.get(campaign_id)
            if ev:
                ev.set()
                self.repo.emit_event(campaign_id, "stop_requested", "Stop requested; halting after active step.")
                return True
            return False

    def is_active(self, campaign_id: str) -> bool:
        with self._lock:
            t = self._threads.get(campaign_id)
            return bool(t and t.is_alive())
