"""Cross-campaign InChIKey physics cache for converged QM/COSMO/SAPT/MD evaluations."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.db.models import connect


def stable_hash(obj: Any) -> str:
    """Return deterministic SHA-256 hex digest of any JSON-serializable object."""
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_cache_key(
    inchikey: str,
    tier: str,
    engine: str,
    method_spec_hash: str,
    regime_config_hash: str,
) -> str:
    raw = f"{inchikey}|{tier}|{engine}|{method_spec_hash}|{regime_config_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class CacheEntry:
    cache_key: str
    inchikey: str
    tier: str
    engine: str
    method_spec_hash: str
    regime_config_hash: str
    software_versions: dict[str, str]
    metrics: dict[str, Any]
    artifact_dir: str | None
    created_at: str


class PhysicsCache:
    """Stores and retrieves converged physics calculations across campaigns by InChIKey."""

    def __init__(self, db_path: Path, cache_root: Path) -> None:
        self.db_path = db_path
        self.cache_root = cache_root
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def get(
        self,
        inchikey: str,
        tier: str,
        engine: str,
        method_spec_hash: str,
        regime_config_hash: str,
    ) -> CacheEntry | None:
        key = compute_cache_key(inchikey, tier, engine, method_spec_hash, regime_config_hash)
        conn = connect(self.db_path)
        try:
            row = conn.execute(
                "SELECT * FROM physics_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            return CacheEntry(
                cache_key=row["cache_key"],
                inchikey=row["inchikey"],
                tier=row["tier"],
                engine=row["engine"],
                method_spec_hash=row["method_spec_hash"],
                regime_config_hash=row["regime_config_hash"],
                software_versions=json.loads(row["software_versions_json"]),
                metrics=json.loads(row["metrics_json"]),
                artifact_dir=row["artifact_dir"],
                created_at=row["created_at"],
            )
        finally:
            conn.close()

    def put(
        self,
        inchikey: str,
        tier: str,
        engine: str,
        method_spec_hash: str,
        regime_config_hash: str,
        metrics: dict[str, Any],
        software_versions: dict[str, str] | None = None,
        source_artifact_dir: Path | None = None,
    ) -> CacheEntry:
        key = compute_cache_key(inchikey, tier, engine, method_spec_hash, regime_config_hash)
        cached_artifact_path: str | None = None

        if source_artifact_dir is not None and source_artifact_dir.exists():
            dest = self.cache_root / inchikey / f"{tier}_{engine}_{key[:12]}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                shutil.rmtree(dest)
            # Copy key scientific artifacts (XYZ, COSMO, inputs, outputs) excluding huge scratch files
            shutil.copytree(
                source_artifact_dir,
                dest,
                ignore=shutil.ignore_patterns("*.gbw", "*.tmp*", "*.ges", "*.densities", "*.opt"),
            )
            cached_artifact_path = str(dest)

        now = datetime.now(timezone.utc).isoformat()
        versions = software_versions or {}
        conn = connect(self.db_path)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO physics_cache (
                    cache_key, inchikey, tier, engine, method_spec_hash,
                    regime_config_hash, software_versions_json, metrics_json,
                    artifact_dir, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    inchikey,
                    tier,
                    engine,
                    method_spec_hash,
                    regime_config_hash,
                    json.dumps(versions, sort_keys=True),
                    json.dumps(metrics, default=str),
                    cached_artifact_path,
                    now,
                ),
            )
            conn.commit()
        finally:
            conn.close()

        return CacheEntry(
            cache_key=key,
            inchikey=inchikey,
            tier=tier,
            engine=engine,
            method_spec_hash=method_spec_hash,
            regime_config_hash=regime_config_hash,
            software_versions=versions,
            metrics=metrics,
            artifact_dir=cached_artifact_path,
            created_at=now,
        )

    def stats(self) -> dict[str, Any]:
        conn = connect(self.db_path)
        try:
            total = conn.execute("SELECT COUNT(*) AS n FROM physics_cache").fetchone()["n"]
            by_engine = [
                dict(r)
                for r in conn.execute(
                    "SELECT tier, engine, COUNT(*) AS count FROM physics_cache GROUP BY tier, engine"
                ).fetchall()
            ]
            return {"total_entries": total, "by_engine": by_engine}
        finally:
            conn.close()
