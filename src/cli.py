"""
Mirage CLI
Rich terminal interface for generating, previewing, and validating synthetic feedback data.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.syntax import Syntax
from rich.text import Text
from rich import box

from .generator import create_generator, records_to_dict
from .config_loader import list_available_industries, load_config
from .models import FeedbackRecord

console = Console()
OUTPUT_DIR = Path(__file__).parent.parent / "outputs"


def _grade_color(grade: str) -> str:
    return {"A": "bright_green", "B": "green", "C": "yellow", "D": "red", "F": "bright_red"}.get(grade, "white")


def _sentiment_color(sentiment: str) -> str:
    return {"positive": "green", "negative": "red", "neutral": "yellow", "mixed": "cyan"}.get(sentiment, "white")


def _print_record(record: FeedbackRecord, idx: int, verbose: bool = False):
    """Pretty-print a single feedback record."""
    val = record.coherence_validation
    grade_color = _grade_color(val.grade)
    sent_color = _sentiment_color(record.feedback.sentiment)

    console.print(
        Panel(
            f"[bold]{record.feedback.text}[/bold]",
            title=f"[cyan]Record #{idx + 1}[/cyan] | [magenta]{record.scenario}[/magenta] | CSAT: [bold]{record.metadata.get('csat_score', '?')}[/bold]/5 | Coherence: [{grade_color}]{val.grade} ({val.overall_score:.2f})[/{grade_color}]",
            subtitle=f"[dim]{record.user.name} · {record.user.role} · {record.user.segment} · [{sent_color}]{record.feedback.sentiment}[/{sent_color}] · {record.timestamp[:10]}[/dim]",
            border_style="dim",
        )
    )

    if verbose:
        # Coherence breakdown table
        t = Table(box=box.SIMPLE, show_header=True, header_style="bold dim")
        t.add_column("Check", style="dim")
        t.add_column("Score", justify="right")
        t.add_column("Passed", justify="center")
        t.add_column("Detail", overflow="fold")

        for check in val.checks:
            t.add_row(
                check.name,
                f"{check.score:.2f}",
                "[green]✓[/green]" if check.passed else "[red]✗[/red]",
                check.detail,
            )
        console.print(t)

        # Metadata
        meta_lines = "\n".join(f"  {k}: {v}" for k, v in record.metadata.items())
        console.print(f"[dim]Metadata:\n{meta_lines}[/dim]")
        console.print(f"[dim]Taxonomy: {', '.join(record.feedback.taxonomy)}[/dim]\n")


def _print_summary(records: list[FeedbackRecord]):
    """Print a generation summary table."""
    total = len(records)
    passed = sum(1 for r in records if r.coherence_validation.passed)
    grades = {}
    for r in records:
        g = r.coherence_validation.grade
        grades[g] = grades.get(g, 0) + 1

    scenarios = {}
    for r in records:
        s = r.scenario
        scenarios[s] = scenarios.get(s, 0) + 1

    avg_score = sum(r.coherence_validation.overall_score for r in records) / max(total, 1)

    console.print()
    console.print(Panel(
        f"[bold green]{total}[/bold green] records generated | "
        f"[bold]{passed}/{total}[/bold] passed coherence | "
        f"Avg score: [bold]{avg_score:.3f}[/bold] | "
        f"Grades: " + " ".join(f"[{_grade_color(g)}]{g}:{c}[/{_grade_color(g)}]" for g, c in sorted(grades.items())),
        title="[bold]Generation Summary[/bold]",
        border_style="green",
    ))

    # Scenario distribution
    t = Table(title="Scenario Distribution", box=box.SIMPLE, show_header=True)
    t.add_column("Scenario", style="cyan")
    t.add_column("Count", justify="right")
    t.add_column("Pct", justify="right")
    for scenario, count in sorted(scenarios.items(), key=lambda x: -x[1]):
        t.add_row(scenario, str(count), f"{count/total*100:.1f}%")
    console.print(t)


@click.group()
def cli():
    """
    Mirage — Coherent Synthetic Feedback Data Generator

    Generate industry-specific customer feedback for sales demos.
    """
    pass


@cli.command()
@click.option("--industry", "-i", required=True, help="Industry slug (e.g. music_streaming)")
@click.option("--count", "-n", default=100, show_default=True, help="Number of records to generate")
@click.option("--seed", "-s", default=42, show_default=True, help="Random seed")
@click.option("--window-days", default=90, show_default=True, help="Timestamp window (days)")
@click.option("--output", "-o", default=None, help="Output JSON file path")
@click.option("--api-key", default=None, envvar="GEMINI_API_KEY", help="Gemini API key")
@click.option("--config", "config_path", default=None, help="Custom YAML config path")
@click.option("--scenario", default=None, help="Force a single scenario for all records")
@click.option("--preview", "show_preview", is_flag=True, default=False, help="Print first 3 records after generation")
def generate(industry, count, seed, window_days, output, api_key, config_path, scenario, show_preview):
    """Generate synthetic feedback records for an industry."""

    console.print(f"\n[bold cyan]Mirage[/bold cyan] — generating [bold]{count}[/bold] records for [bold]{industry}[/bold]\n")

    # Load config
    try:
        cfg = load_config(industry, config_path=config_path)
    except FileNotFoundError as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)

    console.print(f"  Company: [bold]{cfg.company_name}[/bold]")
    console.print(f"  Scenarios: {', '.join(cfg.scenarios.keys())}")
    console.print(f"  Terminology pool: {len(cfg.terminology)} terms")
    console.print()

    # Build generator
    gen = create_generator(industry, api_key=api_key, config_path=config_path)

    if gen.llm.available:
        console.print("[green]✓[/green] Gemini API connected — using LLM text generation")
    else:
        console.print("[yellow]![/yellow] No Gemini API key — using template fallback (set GEMINI_API_KEY for LLM generation)")
    console.print()

    # Generate with progress bar
    records = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Generating...", total=count)

        def on_progress(done, total):
            progress.update(task, completed=done)

        records = gen.generate(
            count=count,
            seed=seed,
            window_days=window_days,
            progress_callback=on_progress,
            force_scenario=scenario,
        )
        progress.update(task, completed=count)

    _print_summary(records)

    # Show preview
    if show_preview:
        console.print("\n[bold]Preview (first 3 records):[/bold]\n")
        for i, r in enumerate(records[:3]):
            _print_record(r, i, verbose=False)

    # Save output
    if output is None:
        OUTPUT_DIR.mkdir(exist_ok=True)
        output = str(OUTPUT_DIR / f"{industry}_{count}records_seed{seed}.json")

    data = records_to_dict(records)
    with open(output, "w") as f:
        json.dump(data, f, indent=2, default=str)

    console.print(f"\n[green]✓[/green] Saved {len(records)} records → [bold]{output}[/bold]\n")


@cli.command()
@click.option("--industry", "-i", required=True, help="Industry slug")
@click.option("--count", "-n", default=5, show_default=True, help="Number of preview records")
@click.option("--seed", "-s", default=99, show_default=True)
@click.option("--api-key", default=None, envvar="GEMINI_API_KEY")
@click.option("--verbose", "-v", is_flag=True, default=False, help="Show coherence check breakdown")
@click.option("--scenario", default=None, help="Force a specific scenario")
def preview(industry, count, seed, api_key, verbose, scenario):
    """Preview a small set of generated records with coherence details."""
    try:
        gen = create_generator(industry, api_key=api_key)
    except FileNotFoundError as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)

    console.print(f"\n[bold cyan]Mirage Preview[/bold cyan] — {industry} ({count} records)\n")

    records = gen.generate(count=count, seed=seed, force_scenario=scenario)

    for i, record in enumerate(records):
        _print_record(record, i, verbose=verbose)

    _print_summary(records)


@cli.command()
@click.argument("json_file")
def validate(json_file):
    """Validate coherence scores in an existing generated JSON file."""
    path = Path(json_file)
    if not path.exists():
        console.print(f"[red]File not found:[/red] {json_file}")
        sys.exit(1)

    with open(path) as f:
        data = json.load(f)

    total = len(data)
    passed = sum(1 for r in data if r["coherence_validation"]["passed"])
    avg = sum(r["coherence_validation"]["overall_score"] for r in data) / max(total, 1)

    grade_dist = {}
    for r in data:
        g = r["coherence_validation"]["grade"]
        grade_dist[g] = grade_dist.get(g, 0) + 1

    check_failures = {}
    for r in data:
        for check in r["coherence_validation"]["checks"]:
            if not check["passed"]:
                n = check["name"]
                check_failures[n] = check_failures.get(n, 0) + 1

    console.print(f"\n[bold]Coherence Report[/bold]: {path.name}\n")
    console.print(f"  Total records : {total}")
    console.print(f"  Passed        : {passed} ({passed/total*100:.1f}%)")
    console.print(f"  Average score : {avg:.3f}")
    console.print(f"  Grade dist    : {grade_dist}")

    if check_failures:
        console.print("\n  [bold]Most common check failures:[/bold]")
        for check, count in sorted(check_failures.items(), key=lambda x: -x[1]):
            console.print(f"    {check}: {count} failures ({count/total*100:.1f}%)")

    console.print()


@cli.command()
def industries():
    """List all available industry configurations."""
    available = list_available_industries()
    if not available:
        console.print("[yellow]No industry configs found.[/yellow]")
        return

    t = Table(title="Available Industries", box=box.SIMPLE, show_header=True)
    t.add_column("Slug", style="cyan")
    t.add_column("Company")
    t.add_column("Scenarios")
    t.add_column("Terminology Terms", justify="right")

    for slug in sorted(available):
        try:
            cfg = load_config(slug)
            t.add_row(
                slug,
                cfg.company_name,
                ", ".join(cfg.scenarios.keys()),
                str(len(cfg.terminology)),
            )
        except Exception as e:
            t.add_row(slug, f"[red]Error: {e}[/red]", "", "")

    console.print(t)


def main():
    cli()


if __name__ == "__main__":
    main()
