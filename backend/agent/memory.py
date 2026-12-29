"""Episodic scientific memory builder: Pareto leaders, baselines, hypotheses, SAPT0 & failure diagnostics."""

from __future__ import annotations

from collections import Counter
from typing import Any

from backend.db.repository import CampaignRepository


def _compact_molecule_record(mol: dict[str, Any]) -> dict[str, Any]:
    props = mol.get("properties", {})
    t0 = props.get("tier0", {})
    t1 = props.get("tier1", {})
    t2 = props.get("tier2a", {})
    sapt = t2.get("sapt0") or {}

    rec: dict[str, Any] = {
        "name": mol.get("name") or mol["id"],
        "smiles": mol["canonical_smiles"],
        "is_baseline": mol["is_baseline"],
        "highest_tier": mol["highest_tier"],
        "pareto_rank": mol["pareto_rank"],
        "composite_score": mol["composite_score"],
        "sa_score": t0.get("sa_score"),
        "mw": t0.get("molecular_weight"),
        "tb_k_est": t0.get("tb_k"),
    }
    if t1:
        rec["tier1_delta_e_co2_kj_mol"] = t1.get("delta_e_co2_xtb_kj_mol")
        rec["tier1_selectivity_kj_mol"] = t1.get("selectivity_delta_e_xtb_kj_mol")
    if t2:
        for key in (
            "delta_e_co2_bsse_kj_mol",
            "selectivity_delta_e_dft_kj_mol",
            "h_co2_abs_bar",
            "primary_selectivity",
            "selectivities",
            "delta_h_abs_kj_mol",
            "working_capacity_mol_kg",
            "pvap_abs_pa",
        ):
            if t2.get(key) is not None:
                rec[key] = t2[key]
    if sapt and sapt.get("converged"):
        rec["sapt0_breakdown"] = {
            "total_kj": sapt.get("total_kj_mol"),
            "elst_kj": sapt.get("elst_kj_mol"),
            "disp_kj": sapt.get("disp_kj_mol"),
            "ind_kj": sapt.get("ind_kj_mol"),
            "exch_kj": sapt.get("exch_kj_mol"),
            "elst_frac": sapt.get("electrostatic_fraction"),
            "disp_frac": sapt.get("dispersion_fraction"),
        }
    return rec


def build_episodic_memory(
    repo: CampaignRepository,
    campaign_id: str,
    user_guidance_history: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble structured scientific context for the LLM discovery agent."""
    molecules = repo.list_molecules(campaign_id)
    hypotheses = repo.list_hypotheses(campaign_id)
    iterations = repo.list_iterations(campaign_id)
    evaluations = repo.list_evaluations(campaign_id)

    baselines = [_compact_molecule_record(m) for m in molecules if m["is_baseline"]]
    pareto_leaders = [
        _compact_molecule_record(m)
        for m in molecules
        if not m["is_baseline"] and m["status"] not in ("rejected_tier0", "failed")
    ][:12]

    # Summarize failure modes (Tier 0 rejections, unintended chemisorption, SCF errors)
    failure_counts: Counter[str] = Counter()
    failure_examples: list[dict[str, Any]] = []
    for m in molecules:
        if m["status"] in ("rejected_tier0", "failed", "chemisorbed"):
            reason = m.get("failure_reason") or "unknown"
            tag = reason.split(":")[0]
            failure_counts[tag] += 1
            if len(failure_examples) < 10:
                failure_examples.append(
                    {
                        "smiles": m["canonical_smiles"],
                        "status": m["status"],
                        "reason": reason[:200],
                    }
                )

    for ev in evaluations:
        if ev["status"] == "failed" and ev.get("error_type"):
            failure_counts[f"{ev['tier']}:{ev['error_type']}"] += 1

    # Recent reflection lessons from prior iterations
    recent_lessons: list[dict[str, Any]] = []
    for it in iterations[-3:]:
        analysis = it.get("llm_analysis") or {}
        if analysis:
            recent_lessons.append(
                {
                    "iter_num": it["iter_num"],
                    "hypervolume": it["hypervolume"],
                    "sar_insights": analysis.get("sar_insights", [])[:4],
                    "failure_lessons": analysis.get("failure_lessons", [])[:3],
                    "next_focus": analysis.get("next_iteration_focus", ""),
                }
            )

    return {
        "total_molecules_tried": len(molecules),
        "already_tested_smiles_sample": [m["canonical_smiles"] for m in molecules[-80:]],
        "industrial_baselines": baselines,
        "top_discovered_candidates": pareto_leaders,
        "hypotheses": [
            {
                "id": h["id"],
                "title": h["title"],
                "status": h["status"],
                "strategy": h["chemical_strategy"],
                "outcome_notes": h["outcome_notes"],
            }
            for h in hypotheses[-15:]
        ],
        "failure_diagnostics": {
            "counts_by_type": dict(failure_counts.most_common(12)),
            "recent_examples": failure_examples,
        },
        "recent_iteration_reflections": recent_lessons,
        "human_steering_guidance": user_guidance_history or [],
    }
