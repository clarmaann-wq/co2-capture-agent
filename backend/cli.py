"""Typer CLI (`co2-agent`) for diagnostics, benchmarking, headless campaigns, steering, and exports."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from backend.agent.loop import CampaignRunner
from backend.config import get_settings
from backend.db.cache import PhysicsCache
from backend.db.repository import CampaignRepository
from backend.export.bundle import export_publication_bundle
from backend.regimes import (
    BudgetConfig,
    GuardrailConfig,
    MethodConfig,
    get_preset_operating_conditions,
)
from backend.simulation.runner import probe_physics_stack
from benchmarks.run_benchmarks import run_calibration_benchmark

app = typer.Typer(
    name="co2-agent",
    help="Autonomous AI molecular discovery agent for physical CO2 capture.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def doctor() -> None:
    """Verify availability and versions of all Tier 0 - Tier 2B physics engines."""
    settings = get_settings()
    info = probe_physics_stack(settings)
    console.print(f"[bold cyan]Platform:[/bold cyan] {info['platform']} | Python {info['python']} | Cores={info['cpu_cores_configured']}")

    table = Table(title="Physics Stack Readiness")
    table.add_column("Engine", style="bold")
    table.add_column("Status")
    table.add_column("Version / Path")

    for name, eng in info["engines"].items():
        status = "[green]READY[/green]" if eng["available"] else "[red]MISSING[/red]"
        detail = eng.get("version") or eng.get("path") or "—"
        table.add_row(name, status, str(detail))
    console.print(table)

    tier_table = Table(title="Pipeline Tier Status")
    tier_table.add_column("Tier")
    tier_table.add_column("Ready")
    for tier, ready in info["tier_readiness"].items():
        tier_table.add_row(tier, "[green]YES[/green]" if ready else "[yellow]NO (WSL2/ORCA needed)[/yellow]")
    console.print(tier_table)


@app.command()
def benchmark(
    regime: str = typer.Option("liquid_solvent", help="liquid_solvent | host_guest"),
    preset: str = typer.Option("pre_combustion_biogas", help="Gas stream preset"),
    tier2: bool = typer.Option(True, help="Run Tier 2A ORCA/openCOSMO-RS/Psi4 calibration"),
) -> None:
    """Run real physics calibration benchmarks on industrial physical CO2 capture baselines."""
    console.print(f"[bold]Running {regime} calibration benchmarks ({preset}, tier2={tier2})...[/bold]")
    results = run_calibration_benchmark(regime_name=regime, preset=preset, tier2=tier2)
    table = Table(title=f"Industrial Baseline Calibration ({regime})")
    table.add_column("Molecule")
    table.add_column("Exp H_CO2 (bar)")
    table.add_column("Calc H_CO2 (bar)")
    table.add_column("Calc DeltaH (kJ/mol)")
    table.add_column("Status")
    for r in results:
        exp_h = r.get("experimental", {}).get("h_co2_298k_bar", "—")
        t2 = r.get("tier2a") or {}
        calc_h = t2.get("h_co2_abs_bar", "—")
        calc_dh = t2.get("delta_h_abs_kj_mol") or t2.get("delta_e_co2_bsse_kj_mol") or "—"
        st = "[red]ERR[/red]" if r.get("error") else "[green]OK[/green]"
        table.add_row(r["short_name"], str(exp_h), str(calc_h), str(calc_dh), st)
    console.print(table)


@app.command()
def run(
    name: str = typer.Option(..., "--name", "-n", help="Campaign name"),
    regime: str = typer.Option("liquid_solvent", help="liquid_solvent | host_guest"),
    preset: str = typer.Option("pre_combustion_biogas", help="Operating stream preset"),
    max_iterations: int = typer.Option(8, help="Max autonomous iterations"),
    proposals: int = typer.Option(12, help="Proposals per iteration"),
    tier2_promote: int = typer.Option(3, help="Candidates promoted to Tier 2A per iteration"),
    max_llm_usd: float = typer.Option(10.0, help="Hard LLM spend limit in USD"),
    seed: list[str] = typer.Option([], "--seed", help="Optional seed SMILES (repeatable)"),
) -> None:
    """Create and execute a discovery campaign synchronously in the terminal."""
    settings = get_settings()
    repo = CampaignRepository(settings.resolved_db_path)
    cache = PhysicsCache(settings.resolved_db_path, settings.resolved_cache_dir)

    cond = get_preset_operating_conditions(preset)
    budgets = BudgetConfig(
        max_iterations=max_iterations,
        proposals_per_iteration=proposals,
        tier2_promote_per_iteration=tier2_promote,
        max_llm_usd=max_llm_usd,
    )
    campaign = repo.create_campaign(
        name=name,
        regime=regime,
        operating_conditions=cond.model_dump(),
        guardrails=GuardrailConfig().model_dump(),
        budgets=budgets.model_dump(),
        method_config=MethodConfig().model_dump(),
        llm_config={"provider": settings.llm_provider, "model": settings.llm_model},
    )
    console.print(f"[bold green]Created campaign {campaign['id']}[/bold green] ({regime} / {preset})")
    runner = CampaignRunner(campaign["id"], repo=repo, cache=cache, settings=settings)
    final = runner.run(seed_smiles=seed)
    console.print(f"[bold]Finished[/bold]: status={final['status']}, stop_reason={final.get('stop_reason')}, best_hv={final['best_hypervolume']:.4f}")


@app.command()
def resume(campaign_id: str) -> None:
    """Resume a paused or interrupted campaign from its SQLite checkpoint."""
    settings = get_settings()
    repo = CampaignRepository(settings.resolved_db_path)
    cache = PhysicsCache(settings.resolved_db_path, settings.resolved_cache_dir)
    runner = CampaignRunner(campaign_id, repo=repo, cache=cache, settings=settings)
    final = runner.run()
    console.print(f"[bold]Resumed & finished[/bold]: status={final['status']}, best_hv={final['best_hypervolume']:.4f}")


@app.command("list")
def list_campaigns() -> None:
    """List all discovery campaigns stored in SQLite."""
    settings = get_settings()
    repo = CampaignRepository(settings.resolved_db_path)
    table = Table(title="Discovery Campaigns")
    table.add_column("ID")
    table.add_column("Name")
    table.add_column("Regime")
    table.add_column("Status")
    table.add_column("Iter")
    table.add_column("Tier2")
    table.add_column("HV")
    table.add_column("LLM $")
    for c in repo.list_campaigns():
        table.add_row(
            c["id"],
            c["name"],
            c["regime"],
            c["status"],
            str(c["current_iteration"]),
            str(c["total_tier2_jobs"]),
            f"{c['best_hypervolume']:.4f}",
            f"${c['total_llm_usd']:.3f}",
        )
    console.print(table)


@app.command()
def steer(
    campaign_id: str,
    guidance: str | None = typer.Option(None, help="Inject natural-language chemical guidance"),
    inject_smiles: list[str] = typer.Option([], "--inject-smiles", help="Inject custom SMILES"),
    blacklist: list[str] = typer.Option([], "--blacklist", help="Blacklist SMARTS pattern"),
    promote_tier2a: str | None = typer.Option(None, help="Promote molecule ID to Tier 2A"),
    promote_tier2b: str | None = typer.Option(None, help="Promote molecule ID to Tier 2B (OpenMM MD)"),
) -> None:
    """Queue mid-run steering directives for an active or paused campaign."""
    settings = get_settings()
    repo = CampaignRepository(settings.resolved_db_path)
    if not repo.get_campaign(campaign_id):
        console.print(f"[red]Campaign '{campaign_id}' not found.[/red]")
        raise typer.Exit(code=1)

    if guidance:
        repo.add_steering_event(campaign_id, "guidance", {"text": guidance})
        console.print(f"[green]Queued guidance:[/green] {guidance}")
    if inject_smiles:
        repo.add_steering_event(campaign_id, "inject_smiles", {"molecules": list(inject_smiles)})
        console.print(f"[green]Queued {len(inject_smiles)} SMILES for evaluation.[/green]")
    if blacklist:
        repo.add_steering_event(campaign_id, "blacklist_smarts", {"smarts": list(blacklist)})
        console.print(f"[green]Queued SMARTS blacklist:[/green] {blacklist}")
    if promote_tier2a:
        repo.add_steering_event(campaign_id, "promote_tier2a", {"molecule_id": promote_tier2a})
        console.print(f"[green]Queued Tier 2A promotion for {promote_tier2a}.[/green]")
    if promote_tier2b:
        repo.add_steering_event(campaign_id, "promote_tier2b", {"molecule_id": promote_tier2b})
        console.print(f"[green]Queued Tier 2B (OpenMM MD) promotion for {promote_tier2b}.[/green]")


@app.command()
def export(
    campaign_id: str,
    out: Path = typer.Option(Path("exports"), "--out", "-o", help="Output directory for publication bundle"),
) -> None:
    """Export protocol.yaml, CSV, SDF/XYZ structures, and Markdown/LaTeX report."""
    settings = get_settings()
    repo = CampaignRepository(settings.resolved_db_path)
    bundle_dir = export_publication_bundle(repo, campaign_id, out / campaign_id, settings=settings)
    console.print(f"[bold green]Exported publication bundle to:[/bold green] {bundle_dir}")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
) -> None:
    """Start the FastAPI backend & React dashboard server."""
    import uvicorn

    uvicorn.run("backend.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
