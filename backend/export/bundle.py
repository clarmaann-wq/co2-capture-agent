"""Export a reproducible publication bundle: protocol.yaml, CSV, SDF/XYZ, Markdown & LaTeX report."""

from __future__ import annotations

import csv
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from backend.config import Settings, get_settings
from backend.db.repository import CampaignRepository
from backend.simulation.runner import probe_physics_stack


def _flatten_molecule_row(m: dict[str, Any]) -> dict[str, Any]:
    props = m.get("properties", {})
    t0 = props.get("tier0", {})
    t1 = props.get("tier1", {})
    t2 = props.get("tier2a", {})
    t2b = props.get("tier2b", {})
    sapt = t2.get("sapt0") or {}
    return {
        "molecule_id": m["id"],
        "name": m["name"],
        "smiles": m["canonical_smiles"],
        "inchikey": m["inchikey"],
        "source": m["source"],
        "is_baseline": m["is_baseline"],
        "highest_tier": m["highest_tier"],
        "status": m["status"],
        "pareto_rank": m["pareto_rank"],
        "composite_score": m["composite_score"],
        "mw": t0.get("molecular_weight"),
        "sa_score": t0.get("sa_score"),
        "tm_k_est": t0.get("tm_k"),
        "tb_k_est": t0.get("tb_k"),
        "xtb_delta_e_co2_kj_mol": t1.get("delta_e_co2_xtb_kj_mol"),
        "xtb_selectivity_kj_mol": t1.get("selectivity_delta_e_xtb_kj_mol"),
        "dft_bsse_delta_e_co2_kj_mol": t2.get("delta_e_co2_bsse_kj_mol"),
        "dft_selectivity_kj_mol": t2.get("selectivity_delta_e_dft_kj_mol"),
        "cosmo_h_co2_bar": t2.get("h_co2_abs_bar"),
        "cosmo_primary_selectivity": t2.get("primary_selectivity"),
        "cosmo_delta_h_abs_kj_mol": t2.get("delta_h_abs_kj_mol"),
        "cosmo_working_capacity_mol_kg": t2.get("working_capacity_mol_kg"),
        "cosmo_pvap_pa": t2.get("pvap_abs_pa"),
        "sapt0_total_kj_mol": sapt.get("total_kj_mol"),
        "sapt0_elst_kj_mol": sapt.get("elst_kj_mol"),
        "sapt0_exch_kj_mol": sapt.get("exch_kj_mol"),
        "sapt0_ind_kj_mol": sapt.get("ind_kj_mol"),
        "sapt0_disp_kj_mol": sapt.get("disp_kj_mol"),
        "openmm_density_kg_m3": t2b.get("density_kg_m3"),
        "failure_reason": m.get("failure_reason") or "",
    }


def _tex_escape(text: str) -> str:
    for ch, rep in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
        text = text.replace(ch, rep)
    return text


def export_publication_bundle(
    repo: CampaignRepository,
    campaign_id: str,
    out_dir: Path,
    settings: Settings | None = None,
) -> Path:
    """Write protocol.yaml, candidates.csv, pareto_structures.sdf, xyz/, report.md, and report.tex."""
    cfg = settings or get_settings()
    campaign = repo.get_campaign(campaign_id)
    if not campaign:
        raise ValueError(f"Campaign '{campaign_id}' not found")

    out_dir.mkdir(parents=True, exist_ok=True)
    xyz_dir = out_dir / "xyz"
    xyz_dir.mkdir(parents=True, exist_ok=True)

    molecules = repo.list_molecules(campaign_id)
    iterations = repo.list_iterations(campaign_id)
    hypotheses = repo.list_hypotheses(campaign_id)
    stack = probe_physics_stack(cfg)

    # 1. Reproducible computational protocol YAML
    protocol = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "campaign_id": campaign["id"],
        "name": campaign["name"],
        "regime": campaign["regime"],
        "status": campaign["status"],
        "stop_reason": campaign.get("stop_reason"),
        "operating_conditions": campaign["operating_conditions"],
        "guardrails": campaign["guardrails"],
        "method_config": campaign["method_config"],
        "budgets": campaign["budgets"],
        "llm_config": campaign["llm_config"],
        "software_environment": stack,
    }
    (out_dir / "protocol.yaml").write_text(yaml.safe_dump(protocol, sort_keys=False), encoding="utf-8")

    # 2. Candidates CSV
    rows = [_flatten_molecule_row(m) for m in molecules]
    csv_path = out_dir / "candidates.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # 3. Converged XYZ complexes & Pareto SDF
    pareto_mols = [m for m in molecules if m["pareto_rank"] == 1 or m["is_baseline"]]
    from rdkit import Chem
    from rdkit.Chem import AllChem

    sdf_writer = Chem.SDWriter(str(out_dir / "pareto_structures.sdf"))
    for m in pareto_mols:
        rdmol = Chem.MolFromSmiles(m["canonical_smiles"])
        if rdmol is not None:
            rdmol = Chem.AddHs(rdmol)
            AllChem.EmbedMolecule(rdmol, randomSeed=42)
            rdmol.SetProp("_Name", m["name"] or m["id"])
            rdmol.SetProp("InChIKey", m["inchikey"])
            rdmol.SetProp("ParetoRank", str(m["pareto_rank"] or ""))
            if m["composite_score"] is not None:
                rdmol.SetProp("CompositeScore", f"{m['composite_score']:.4f}")
            sdf_writer.write(rdmol)

        props = m.get("properties", {})
        xyz_src = (
            (props.get("tier2a") or {}).get("optimized_complex_xyz")
            or (props.get("tier2a") or {}).get("best_co2_complex_xyz")
            or (props.get("tier1") or {}).get("best_co2_complex_xyz")
        )
        if xyz_src and Path(xyz_src).is_file():
            shutil.copy2(xyz_src, xyz_dir / f"{m['id']}_{m['inchikey'][:10]}.xyz")
    sdf_writer.close()

    # 4. Markdown Scientific Summary Report
    baselines = [r for r in rows if r["is_baseline"]]
    champions = [r for r in rows if not r["is_baseline"] and r["pareto_rank"] == 1]

    md_lines = [
        f"# Physical CO2 Capture Discovery Report — {campaign['name']}",
        "",
        f"- **Campaign ID**: `{campaign['id']}`",
        f"- **Regime**: `{campaign['regime']}`",
        f"- **Status**: `{campaign['status']}` (Stop reason: `{campaign.get('stop_reason') or 'n/a'}`)",
        f"- **Iterations Completed**: {len(iterations)} | **Molecules Evaluated**: {len(molecules)} | **Best Pareto Hypervolume**: `{campaign['best_hypervolume']:.4f}`",
        f"- **Tier 2A Jobs**: {campaign['total_tier2_jobs']} | **Estimated LLM Spend**: `${campaign['total_llm_usd']:.4f}`",
        "",
        "## 1. Operating Conditions & Protocol",
        "```yaml",
        yaml.safe_dump(
            {
                "operating_conditions": campaign["operating_conditions"],
                "method_config": campaign["method_config"],
            },
            sort_keys=False,
        ).strip(),
        "```",
        "",
        "## 2. Top Pareto-Optimal Discovered Candidates vs. Industrial Baselines",
        "",
        "| Name | SMILES | Baseline | Tier | Score | H_CO2 (bar) | Selectivity | DeltaH (kJ/mol) | Work Cap (mol/kg) | SA |",
        "| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in champions[:12] + baselines[:8]:
        dh = r["cosmo_delta_h_abs_kj_mol"] or r["dft_bsse_delta_e_co2_kj_mol"] or r["xtb_delta_e_co2_kj_mol"]
        sel = r["cosmo_primary_selectivity"] or r["dft_selectivity_kj_mol"] or r["xtb_selectivity_kj_mol"]
        md_lines.append(
            f"| {r['name'] or r['molecule_id']} | `{r['smiles']}` | {'Yes' if r['is_baseline'] else 'No'} | "
            f"{r['highest_tier']} | {r['composite_score'] or ''} | {r['cosmo_h_co2_bar'] or ''} | "
            f"{sel or ''} | {dh or ''} | {r['cosmo_working_capacity_mol_kg'] or ''} | {r['sa_score'] or ''} |"
        )

    sapt_rows = [r for r in (champions + baselines) if r["sapt0_total_kj_mol"] is not None]
    if sapt_rows:
        md_lines.extend(
            [
                "",
                "## 3. Psi4 SAPT0 Energy Decomposition Analysis (kJ/mol)",
                "",
                "| Name | Total | Electrostatics | Exchange | Induction | Dispersion |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in sapt_rows[:12]:
            md_lines.append(
                f"| {r['name'] or r['molecule_id']} | {r['sapt0_total_kj_mol']} | {r['sapt0_elst_kj_mol']} | "
                f"{r['sapt0_exch_kj_mol']} | {r['sapt0_ind_kj_mol']} | {r['sapt0_disp_kj_mol']} |"
            )

    md_lines.extend(["", "## 4. Scientific Hypothesis Lineage", ""])
    for h in hypotheses:
        md_lines.append(f"- **[{h['status'].upper()}] {h['title']}**: {h['rationale']}")
        if h.get("outcome_notes"):
            md_lines.append(f"  - *Outcome*: {h['outcome_notes']}")

    (out_dir / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 5. Publication-ready LaTeX summary table & document (`report.tex`)
    tex_lines = [
        r"\documentclass[11pt]{article}",
        r"\usepackage{booktabs,geometry,amsmath}",
        r"\geometry{margin=0.8in}",
        r"\begin{document}",
        rf"\section*{{Physical $\mathrm{{CO}}_2$ Capture Discovery Summary: {_tex_escape(campaign['name'])}}}",
        rf"Regime: \texttt{{{_tex_escape(campaign['regime'])}}}, Best Hypervolume: {campaign['best_hypervolume']:.4f}, "
        rf"Molecules Evaluated: {len(molecules)}, Tier 2A Jobs: {campaign['total_tier2_jobs']}.",
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{Top Pareto-optimal physical $\mathrm{CO}_2$ capture candidates compared with industrial baselines.}",
        r"\begin{tabular}{l l c r r r r}",
        r"\toprule",
        r"Candidate & Tier & Baseline & Score & $\Delta H$ (kJ/mol) & Selectivity & SA \\",
        r"\midrule",
    ]
    for r in champions[:10] + baselines[:6]:
        dh = r["cosmo_delta_h_abs_kj_mol"] or r["dft_bsse_delta_e_co2_kj_mol"] or r["xtb_delta_e_co2_kj_mol"] or ""
        sel = r["cosmo_primary_selectivity"] or r["dft_selectivity_kj_mol"] or r["xtb_selectivity_kj_mol"] or ""
        tex_lines.append(
            f"{_tex_escape(str(r['name'] or r['molecule_id'])[:28])} & {_tex_escape(str(r['highest_tier']))} & "
            f"{'Yes' if r['is_baseline'] else 'No'} & {r['composite_score'] or ''} & {dh} & {sel} & {r['sa_score'] or ''} \\\\"
        )
    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            r"\end{document}",
        ]
    )
    (out_dir / "report.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    return out_dir
