"""SQLite DDL schema for campaigns, iterations, hypotheses, molecules, evaluations, and cache."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 10000;

CREATE TABLE IF NOT EXISTS campaigns (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    regime TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'created',
    description TEXT NOT NULL DEFAULT '',
    operating_conditions_json TEXT NOT NULL,
    guardrails_json TEXT NOT NULL,
    budgets_json TEXT NOT NULL,
    method_config_json TEXT NOT NULL,
    llm_config_json TEXT NOT NULL,
    current_iteration INTEGER NOT NULL DEFAULT 0,
    total_tier2_jobs INTEGER NOT NULL DEFAULT 0,
    total_llm_usd REAL NOT NULL DEFAULT 0.0,
    best_hypervolume REAL NOT NULL DEFAULT 0.0,
    plateau_counter INTEGER NOT NULL DEFAULT 0,
    stop_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS iterations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    iter_num INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    phase TEXT NOT NULL DEFAULT 'proposing',
    proposals_count INTEGER NOT NULL DEFAULT 0,
    tier0_passed_count INTEGER NOT NULL DEFAULT 0,
    tier1_completed_count INTEGER NOT NULL DEFAULT 0,
    tier2_completed_count INTEGER NOT NULL DEFAULT 0,
    hypervolume REAL NOT NULL DEFAULT 0.0,
    summary TEXT NOT NULL DEFAULT '',
    llm_analysis_json TEXT NOT NULL DEFAULT '{}',
    started_at TEXT NOT NULL,
    finished_at TEXT,
    UNIQUE(campaign_id, iter_num)
);

CREATE TABLE IF NOT EXISTS hypotheses (
    id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    iteration_id INTEGER REFERENCES iterations(id) ON DELETE SET NULL,
    parent_hypothesis_id TEXT REFERENCES hypotheses(id) ON DELETE SET NULL,
    title TEXT NOT NULL,
    rationale TEXT NOT NULL,
    chemical_strategy TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    outcome_notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS molecules (
    id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    iteration_id INTEGER REFERENCES iterations(id) ON DELETE SET NULL,
    hypothesis_id TEXT REFERENCES hypotheses(id) ON DELETE SET NULL,
    smiles TEXT NOT NULL,
    canonical_smiles TEXT NOT NULL,
    inchikey TEXT NOT NULL,
    name TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'llm',
    is_baseline INTEGER NOT NULL DEFAULT 0,
    highest_tier TEXT NOT NULL DEFAULT 'tier0',
    status TEXT NOT NULL DEFAULT 'pending',
    pareto_rank INTEGER,
    pareto_dominated INTEGER NOT NULL DEFAULT 1,
    composite_score REAL,
    acquisition_score REAL,
    properties_json TEXT NOT NULL DEFAULT '{}',
    failure_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(campaign_id, inchikey)
);

CREATE TABLE IF NOT EXISTS evaluations (
    id TEXT PRIMARY KEY,
    molecule_id TEXT NOT NULL REFERENCES molecules(id) ON DELETE CASCADE,
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    tier TEXT NOT NULL,
    engine TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    cache_hit INTEGER NOT NULL DEFAULT 0,
    method_spec_hash TEXT NOT NULL,
    regime_config_hash TEXT NOT NULL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    artifact_dir TEXT,
    stdout_tail TEXT,
    error_type TEXT,
    error_detail TEXT,
    wall_seconds REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS physics_cache (
    cache_key TEXT PRIMARY KEY,
    inchikey TEXT NOT NULL,
    tier TEXT NOT NULL,
    engine TEXT NOT NULL,
    method_spec_hash TEXT NOT NULL,
    regime_config_hash TEXT NOT NULL,
    software_versions_json TEXT NOT NULL DEFAULT '{}',
    metrics_json TEXT NOT NULL,
    artifact_dir TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS steering_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    consumed INTEGER NOT NULL DEFAULT 0,
    applied_at_iteration INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    iteration_id INTEGER REFERENCES iterations(id) ON DELETE SET NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    purpose TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_usd REAL NOT NULL DEFAULT 0.0,
    latency_s REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS campaign_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    event_type TEXT NOT NULL,
    level TEXT NOT NULL DEFAULT 'info',
    message TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_molecules_campaign ON molecules(campaign_id, status);
CREATE INDEX IF NOT EXISTS idx_molecules_inchikey ON molecules(inchikey);
CREATE INDEX IF NOT EXISTS idx_evaluations_molecule ON evaluations(molecule_id, tier);
CREATE INDEX IF NOT EXISTS idx_cache_lookup ON physics_cache(inchikey, tier, engine);
CREATE INDEX IF NOT EXISTS idx_events_campaign ON campaign_events(campaign_id, id);
CREATE INDEX IF NOT EXISTS idx_steering_pending ON steering_events(campaign_id, consumed);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 10000;")
    return conn


def init_db(db_path: Path) -> None:
    conn = connect(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()
