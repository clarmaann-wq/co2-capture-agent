"""Transactional SQLite repository for campaigns, iterations, molecules, steering, and events."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.db.models import connect, init_db


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class CampaignRepository:
    """Thread-safe SQLite repository with crash-recovery and SSE event log support."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        init_db(db_path)

    # ------------------------------------------------------------------
    # Crash recovery
    # ------------------------------------------------------------------
    def recover_interrupted_runs(self) -> int:
        """Mark stale 'running' campaigns/evaluations after an unexpected restart as paused/interrupted."""
        now = _utc_now()
        conn = connect(self.db_path)
        try:
            cur = conn.execute(
                """
                UPDATE campaigns
                SET status = 'paused', updated_at = ?
                WHERE status = 'running'
                """,
                (now,),
            )
            recovered = cur.rowcount
            conn.execute(
                """
                UPDATE evaluations
                SET status = 'interrupted', finished_at = ?, error_type = 'process_restart',
                    error_detail = 'Evaluation interrupted by server shutdown; eligible for resume.'
                WHERE status = 'running'
                """,
                (now,),
            )
            conn.commit()
            return recovered
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Campaigns
    # ------------------------------------------------------------------
    def create_campaign(
        self,
        name: str,
        regime: str,
        operating_conditions: dict[str, Any],
        guardrails: dict[str, Any],
        budgets: dict[str, Any],
        method_config: dict[str, Any],
        llm_config: dict[str, Any],
        description: str = "",
    ) -> dict[str, Any]:
        cid = _new_id("cmp")
        now = _utc_now()
        conn = connect(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO campaigns (
                    id, name, regime, status, description,
                    operating_conditions_json, guardrails_json, budgets_json,
                    method_config_json, llm_config_json, created_at, updated_at
                ) VALUES (?, ?, ?, 'created', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    name,
                    regime,
                    description,
                    json.dumps(operating_conditions),
                    json.dumps(guardrails),
                    json.dumps(budgets),
                    json.dumps(method_config),
                    json.dumps(llm_config),
                    now,
                    now,
                ),
            )
            conn.commit()
        finally:
            conn.close()
        return self.get_campaign(cid)  # type: ignore[return-value]

    def _deserialize_campaign(self, row: Any) -> dict[str, Any]:
        d = dict(row)
        for field in (
            "operating_conditions_json",
            "guardrails_json",
            "budgets_json",
            "method_config_json",
            "llm_config_json",
        ):
            clean_key = field.replace("_json", "")
            d[clean_key] = json.loads(d.pop(field))
        return d

    def get_campaign(self, campaign_id: str) -> dict[str, Any] | None:
        conn = connect(self.db_path)
        try:
            row = conn.execute("SELECT * FROM campaigns WHERE id = ?", (campaign_id,)).fetchone()
            return self._deserialize_campaign(row) if row else None
        finally:
            conn.close()

    def list_campaigns(self) -> list[dict[str, Any]]:
        conn = connect(self.db_path)
        try:
            rows = conn.execute("SELECT * FROM campaigns ORDER BY created_at DESC").fetchall()
            return [self._deserialize_campaign(r) for r in rows]
        finally:
            conn.close()

    def update_campaign(self, campaign_id: str, **fields: Any) -> dict[str, Any] | None:
        json_map = {
            "operating_conditions": "operating_conditions_json",
            "guardrails": "guardrails_json",
            "budgets": "budgets_json",
            "method_config": "method_config_json",
            "llm_config": "llm_config_json",
        }
        cols: list[str] = []
        vals: list[Any] = []
        for k, v in fields.items():
            if k in json_map:
                cols.append(f"{json_map[k]} = ?")
                vals.append(json.dumps(v))
            else:
                cols.append(f"{k} = ?")
                vals.append(v)
        cols.append("updated_at = ?")
        vals.append(_utc_now())
        vals.append(campaign_id)

        conn = connect(self.db_path)
        try:
            conn.execute(f"UPDATE campaigns SET {', '.join(cols)} WHERE id = ?", vals)
            conn.commit()
        finally:
            conn.close()
        return self.get_campaign(campaign_id)

    # ------------------------------------------------------------------
    # Iterations
    # ------------------------------------------------------------------
    def start_iteration(self, campaign_id: str, iter_num: int) -> int:
        now = _utc_now()
        conn = connect(self.db_path)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO iterations (
                    campaign_id, iter_num, status, phase, started_at
                ) VALUES (?, ?, 'running', 'initializing', ?)
                """,
                (campaign_id, iter_num, now),
            )
            conn.execute(
                "UPDATE campaigns SET current_iteration = ?, updated_at = ? WHERE id = ?",
                (iter_num, now, campaign_id),
            )
            row = conn.execute(
                "SELECT id FROM iterations WHERE campaign_id = ? AND iter_num = ?",
                (campaign_id, iter_num),
            ).fetchone()
            conn.commit()
            return int(row["id"])
        finally:
            conn.close()

    def update_iteration(self, iteration_id: int, **fields: Any) -> None:
        cols: list[str] = []
        vals: list[Any] = []
        for k, v in fields.items():
            if k == "llm_analysis":
                cols.append("llm_analysis_json = ?")
                vals.append(json.dumps(v, default=str))
            else:
                cols.append(f"{k} = ?")
                vals.append(v)
        vals.append(iteration_id)
        conn = connect(self.db_path)
        try:
            conn.execute(f"UPDATE iterations SET {', '.join(cols)} WHERE id = ?", vals)
            conn.commit()
        finally:
            conn.close()

    def list_iterations(self, campaign_id: str) -> list[dict[str, Any]]:
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM iterations WHERE campaign_id = ? ORDER BY iter_num ASC",
                (campaign_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["llm_analysis"] = json.loads(d.pop("llm_analysis_json"))
                out.append(d)
            return out
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Hypotheses
    # ------------------------------------------------------------------
    def create_hypothesis(
        self,
        campaign_id: str,
        iteration_id: int | None,
        title: str,
        rationale: str,
        chemical_strategy: str = "",
        parent_hypothesis_id: str | None = None,
    ) -> dict[str, Any]:
        hid = _new_id("hyp")
        now = _utc_now()
        conn = connect(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO hypotheses (
                    id, campaign_id, iteration_id, parent_hypothesis_id,
                    title, rationale, chemical_strategy, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?)
                """,
                (hid, campaign_id, iteration_id, parent_hypothesis_id, title, rationale, chemical_strategy, now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM hypotheses WHERE id = ?", (hid,)).fetchone()
            return dict(row)
        finally:
            conn.close()

    def update_hypothesis(self, hypothesis_id: str, status: str, outcome_notes: str) -> None:
        conn = connect(self.db_path)
        try:
            conn.execute(
                "UPDATE hypotheses SET status = ?, outcome_notes = ? WHERE id = ?",
                (status, outcome_notes, hypothesis_id),
            )
            conn.commit()
        finally:
            conn.close()

    def list_hypotheses(self, campaign_id: str) -> list[dict[str, Any]]:
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM hypotheses WHERE campaign_id = ? ORDER BY created_at ASC",
                (campaign_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Molecules
    # ------------------------------------------------------------------
    def upsert_molecule(
        self,
        campaign_id: str,
        smiles: str,
        canonical_smiles: str,
        inchikey: str,
        iteration_id: int | None = None,
        hypothesis_id: str | None = None,
        name: str = "",
        source: str = "llm",
        is_baseline: bool = False,
        status: str = "pending",
        properties: dict[str, Any] | None = None,
        failure_reason: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Insert a unique molecule per campaign (by InChIKey). Returns (record, created)."""
        now = _utc_now()
        conn = connect(self.db_path)
        try:
            existing = conn.execute(
                "SELECT * FROM molecules WHERE campaign_id = ? AND inchikey = ?",
                (campaign_id, inchikey),
            ).fetchone()
            if existing is not None:
                return self._deserialize_molecule(existing), False

            mid = _new_id("mol")
            conn.execute(
                """
                INSERT INTO molecules (
                    id, campaign_id, iteration_id, hypothesis_id, smiles,
                    canonical_smiles, inchikey, name, source, is_baseline,
                    highest_tier, status, properties_json, failure_reason,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'tier0', ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    campaign_id,
                    iteration_id,
                    hypothesis_id,
                    smiles,
                    canonical_smiles,
                    inchikey,
                    name,
                    source,
                    1 if is_baseline else 0,
                    status,
                    json.dumps(properties or {}, default=str),
                    failure_reason,
                    now,
                    now,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM molecules WHERE id = ?", (mid,)).fetchone()
            return self._deserialize_molecule(row), True
        finally:
            conn.close()

    def _deserialize_molecule(self, row: Any) -> dict[str, Any]:
        d = dict(row)
        d["is_baseline"] = bool(d["is_baseline"])
        d["pareto_dominated"] = bool(d["pareto_dominated"])
        d["properties"] = json.loads(d.pop("properties_json"))
        return d

    def get_molecule(self, molecule_id: str) -> dict[str, Any] | None:
        conn = connect(self.db_path)
        try:
            row = conn.execute("SELECT * FROM molecules WHERE id = ?", (molecule_id,)).fetchone()
            return self._deserialize_molecule(row) if row else None
        finally:
            conn.close()

    def update_molecule(self, molecule_id: str, **fields: Any) -> dict[str, Any] | None:
        cols: list[str] = []
        vals: list[Any] = []
        for k, v in fields.items():
            if k == "properties":
                cols.append("properties_json = ?")
                vals.append(json.dumps(v, default=str))
            elif k in ("is_baseline", "pareto_dominated"):
                cols.append(f"{k} = ?")
                vals.append(1 if v else 0)
            else:
                cols.append(f"{k} = ?")
                vals.append(v)
        cols.append("updated_at = ?")
        vals.append(_utc_now())
        vals.append(molecule_id)

        conn = connect(self.db_path)
        try:
            conn.execute(f"UPDATE molecules SET {', '.join(cols)} WHERE id = ?", vals)
            conn.commit()
        finally:
            conn.close()
        return self.get_molecule(molecule_id)

    def list_molecules(self, campaign_id: str) -> list[dict[str, Any]]:
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                """
                SELECT * FROM molecules
                WHERE campaign_id = ?
                ORDER BY
                    CASE WHEN pareto_rank IS NULL THEN 9999 ELSE pareto_rank END ASC,
                    COALESCE(composite_score, -1e9) DESC,
                    created_at ASC
                """,
                (campaign_id,),
            ).fetchall()
            return [self._deserialize_molecule(r) for r in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Evaluations
    # ------------------------------------------------------------------
    def create_evaluation(
        self,
        molecule_id: str,
        campaign_id: str,
        tier: str,
        engine: str,
        method_spec_hash: str,
        regime_config_hash: str,
        artifact_dir: str | None = None,
        status: str = "running",
        cache_hit: bool = False,
    ) -> str:
        eid = _new_id("eval")
        now = _utc_now()
        conn = connect(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO evaluations (
                    id, molecule_id, campaign_id, tier, engine, status, cache_hit,
                    method_spec_hash, regime_config_hash, artifact_dir, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    molecule_id,
                    campaign_id,
                    tier,
                    engine,
                    status,
                    1 if cache_hit else 0,
                    method_spec_hash,
                    regime_config_hash,
                    artifact_dir,
                    now,
                ),
            )
            conn.commit()
            return eid
        finally:
            conn.close()

    def complete_evaluation(
        self,
        evaluation_id: str,
        status: str,
        metrics: dict[str, Any] | None = None,
        wall_seconds: float = 0.0,
        artifact_dir: str | None = None,
        stdout_tail: str | None = None,
        error_type: str | None = None,
        error_detail: str | None = None,
    ) -> None:
        now = _utc_now()
        conn = connect(self.db_path)
        try:
            conn.execute(
                """
                UPDATE evaluations
                SET status = ?, metrics_json = ?, wall_seconds = ?,
                    artifact_dir = COALESCE(?, artifact_dir),
                    stdout_tail = ?, error_type = ?, error_detail = ?, finished_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    json.dumps(metrics or {}, default=str),
                    wall_seconds,
                    artifact_dir,
                    stdout_tail,
                    error_type,
                    error_detail,
                    now,
                    evaluation_id,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def list_evaluations(self, campaign_id: str, molecule_id: str | None = None) -> list[dict[str, Any]]:
        conn = connect(self.db_path)
        try:
            if molecule_id:
                rows = conn.execute(
                    "SELECT * FROM evaluations WHERE campaign_id = ? AND molecule_id = ? ORDER BY created_at ASC",
                    (campaign_id, molecule_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM evaluations WHERE campaign_id = ? ORDER BY created_at ASC",
                    (campaign_id,),
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["cache_hit"] = bool(d["cache_hit"])
                d["metrics"] = json.loads(d.pop("metrics_json"))
                out.append(d)
            return out
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Steering Queue & Live Campaign Events
    # ------------------------------------------------------------------
    def add_steering_event(self, campaign_id: str, event_type: str, payload: dict[str, Any]) -> int:
        now = _utc_now()
        conn = connect(self.db_path)
        try:
            cur = conn.execute(
                """
                INSERT INTO steering_events (campaign_id, event_type, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (campaign_id, event_type, json.dumps(payload, default=str), now),
            )
            conn.commit()
            return int(cur.lastrowid)
        finally:
            conn.close()

    def consume_pending_steering(self, campaign_id: str, iter_num: int) -> list[dict[str, Any]]:
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                """
                SELECT * FROM steering_events
                WHERE campaign_id = ? AND consumed = 0
                ORDER BY id ASC
                """,
                (campaign_id,),
            ).fetchall()
            events = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d.pop("payload_json"))
                events.append(d)
            if events:
                conn.execute(
                    """
                    UPDATE steering_events
                    SET consumed = 1, applied_at_iteration = ?
                    WHERE campaign_id = ? AND consumed = 0
                    """,
                    (iter_num, campaign_id),
                )
                conn.commit()
            return events
        finally:
            conn.close()

    def list_steering_events(self, campaign_id: str) -> list[dict[str, Any]]:
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM steering_events WHERE campaign_id = ? ORDER BY id ASC",
                (campaign_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["consumed"] = bool(d["consumed"])
                d["payload"] = json.loads(d.pop("payload_json"))
                out.append(d)
            return out
        finally:
            conn.close()

    def log_llm_usage(
        self,
        campaign_id: str,
        iteration_id: int | None,
        provider: str,
        model: str,
        purpose: str,
        input_tokens: int,
        output_tokens: int,
        estimated_usd: float,
        latency_s: float,
    ) -> None:
        now = _utc_now()
        conn = connect(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO llm_usage (
                    campaign_id, iteration_id, provider, model, purpose,
                    input_tokens, output_tokens, estimated_usd, latency_s, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    campaign_id,
                    iteration_id,
                    provider,
                    model,
                    purpose,
                    input_tokens,
                    output_tokens,
                    estimated_usd,
                    latency_s,
                    now,
                ),
            )
            conn.execute(
                "UPDATE campaigns SET total_llm_usd = total_llm_usd + ?, updated_at = ? WHERE id = ?",
                (estimated_usd, now, campaign_id),
            )
            conn.commit()
        finally:
            conn.close()

    def emit_event(
        self,
        campaign_id: str,
        event_type: str,
        message: str,
        level: str = "info",
        payload: dict[str, Any] | None = None,
    ) -> int:
        now = _utc_now()
        conn = connect(self.db_path)
        try:
            cur = conn.execute(
                """
                INSERT INTO campaign_events (campaign_id, event_type, level, message, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (campaign_id, event_type, level, message, json.dumps(payload or {}, default=str), now),
            )
            conn.commit()
            return int(cur.lastrowid)
        finally:
            conn.close()

    def list_events(self, campaign_id: str, after_id: int = 0, limit: int = 200) -> list[dict[str, Any]]:
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                """
                SELECT * FROM campaign_events
                WHERE campaign_id = ? AND id > ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (campaign_id, after_id, limit),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d.pop("payload_json"))
                out.append(d)
            return out
        finally:
            conn.close()
