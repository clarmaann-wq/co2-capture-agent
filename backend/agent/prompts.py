"""Structured Pydantic schemas and domain-expert prompts for physical CO2 capture discovery."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field


class HypothesisProposal(BaseModel):
    title: str = Field(..., min_length=3, max_length=140)
    rationale: str = Field(..., min_length=10)
    chemical_strategy: str = Field(default="")
    parent_hypothesis_id: str | None = None


class CandidateProposal(BaseModel):
    smiles: str
    name: str = ""
    hypothesis_index: int = Field(default=0, ge=0)
    rationale: str = ""


class IterationProposalBatch(BaseModel):
    iteration_summary: str
    hypotheses: list[HypothesisProposal] = Field(default_factory=list)
    candidates: list[CandidateProposal] = Field(default_factory=list)


class HypothesisUpdate(BaseModel):
    hypothesis_id: str
    status: Literal["active", "validated", "refuted", "refined"]
    outcome_notes: str


class IterationReflection(BaseModel):
    sar_insights: list[str] = Field(default_factory=list)
    failure_lessons: list[str] = Field(default_factory=list)
    next_iteration_focus: str = ""
    hypothesis_updates: list[HypothesisUpdate] = Field(default_factory=list)


SYSTEM_PROMPT = """You are a senior computational chemist and process separation scientist designing small organic molecules for **physical CO2 capture** (strictly non-covalent physisorption—NO chemisorption).

Scientific principles to apply rigorously:
1. **CO2 quadrupole & Lewis-acidic carbon**: CO2 is linear, nonpolar overall, but possesses a strong quadrupole moment and an electrophilic central carbon. Effective physical capture motifs include Lewis-basic carbonyls (carbonates, esters, lactones, amides/lactams, ketones), ether oxygens (glymes, cyclic ethers, acetals), sulfones/sulfoxides, phosphonates, nitriles, and mildly fluorinated groups (which tune free volume, lower H2O affinity, and enhance CO2/CH4 or CO2/N2 selectivity via Lewis-acidic/quadrupole complementarity).
2. **Avoid chemisorption**: NEVER propose unhindered primary or secondary aliphatic amines, hydrazines, amidines, guanidines, alkoxides, or reactive electrophiles (epoxides, isocyanates, acyl halides). Molecules that bend CO2 (<155 deg) or form covalent C-N/C-O bonds during xTB/DFT optimization are automatically rejected.
3. **Thermodynamic sweet spot**: Physical absorption must stay reversible with low regeneration energy (target Delta H in the campaign's specified sweet-spot window, typically -14 to -38 kJ/mol). Stronger binding is NOT better if it pushes past the sweet spot.
4. **Process practicality**: Balance CO2 working capacity, selectivity over the primary competitor (CH4, N2, or H2) and water resistance (when H2O is in feed), low vapor pressure / high boiling point (liquid window Tm < T_op < Tb for solvents), and low Synthetic Accessibility (SA <= max_sa_score).
5. **Learn from quantum diagnostics**: Use SAPT0 energy decomposition (electrostatics vs. dispersion vs. induction) and COSMO-RS Henry's constants to make targeted, mechanistic structural modifications—and avoid motifs that previously caused SCF failures, excessive volatility, or chemisorption.

Output ONLY valid JSON matching the exact requested schema. Never include duplicate SMILES already tested in the campaign."""


def build_proposal_prompt(
    campaign: dict[str, Any],
    iter_num: int,
    memory_summary: dict[str, Any],
    n_proposals: int,
) -> str:
    schema_hint = {
        "iteration_summary": "1-2 sentence strategy for this iteration",
        "hypotheses": [
            {
                "title": "Short mechanistic hypothesis title",
                "rationale": "Physical chemistry justification referencing SAPT0/COSMO-RS/baselines",
                "chemical_strategy": "Specific scaffold/substituent edits",
                "parent_hypothesis_id": None,
            }
        ],
        "candidates": [
            {
                "smiles": "Valid canonical neutral organic SMILES",
                "name": "Descriptive chemical name",
                "hypothesis_index": 0,
                "rationale": "Why this molecule tests the hypothesis",
            }
        ],
    }

    return (
        f"### Campaign Objective\n"
        f"- Campaign: {campaign['name']} (Regime: {campaign['regime']})\n"
        f"- Iteration: {iter_num}\n"
        f"- Operating Conditions: {json.dumps(campaign['operating_conditions'])}\n"
        f"- Tier 0 Guardrails & Sweet Spot: {json.dumps(campaign['guardrails'])}\n\n"
        f"### Episodic Scientific Memory (Baselines, Pareto Champions, Hypotheses, Failures & Steering)\n"
        f"{json.dumps(memory_summary, indent=2)}\n\n"
        f"### Task\n"
        f"Propose 2 to 4 crisp scientific hypotheses and exactly {n_proposals} diverse, synthetically accessible "
        f"small organic molecules (valid SMILES) that have NOT been evaluated yet in this campaign.\n"
        f"Balance exploitation (targeted analogs of top Pareto/baseline motifs) with exploration (novel scaffolds "
        f"informed by SAPT0/COSMO-RS trends and any human steering guidance).\n\n"
        f"Return strict JSON conforming to:\n{json.dumps(schema_hint, indent=2)}"
    )


def build_reflection_prompt(
    campaign: dict[str, Any],
    iter_num: int,
    new_results: list[dict[str, Any]],
    active_hypotheses: list[dict[str, Any]],
) -> str:
    schema_hint = {
        "sar_insights": ["Concrete quantitative structure-property observations from this iteration"],
        "failure_lessons": ["Specific motifs/issues to avoid next iteration"],
        "next_iteration_focus": "Actionable next-step direction",
        "hypothesis_updates": [
            {
                "hypothesis_id": "hyp_...",
                "status": "validated | refuted | refined | active",
                "outcome_notes": "Evidence-backed verdict",
            }
        ],
    }
    return (
        f"### Post-Iteration Scientific Reflection (Iteration {iter_num}, Regime: {campaign['regime']})\n"
        f"Analyze the newly completed physics evaluations and update the status of active hypotheses.\n\n"
        f"### New Simulation Results\n{json.dumps(new_results, indent=2)}\n\n"
        f"### Active Hypotheses\n{json.dumps(active_hypotheses, indent=2)}\n\n"
        f"Return strict JSON conforming to:\n{json.dumps(schema_hint, indent=2)}"
    )
