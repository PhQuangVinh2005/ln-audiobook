"""CLI entry point. M0 deliberately exposes doctor only."""
from pathlib import Path
from typing import Annotated

from rich.console import Console
from rich.table import Table
import typer

from lnab.config import load_config
from lnab.doctor import run_doctor

app = typer.Typer(no_args_is_help=True, help="Local novel pipeline — M0 diagnostics only.")


@app.callback()
def main():
    """LN-Audiobook command group (production stages are not implemented yet)."""


@app.command()
def doctor(
    config: Annotated[Path, typer.Option(help="Repository-relative settings")] = Path("config/default.yaml"),
    pdf: Annotated[Path | None, typer.Option(help="Private book PDF used only for a smoke page")] = None,
    page: Annotated[int | None, typer.Option(min=1, help="Physical PDF page, 1-based")] = None,
    reference: Annotated[Path | None, typer.Option(help="Consented narrator WAV")] = None,
    voice_consent: Annotated[bool, typer.Option(help="Confirm ownership/permission for this voice")] = False,
    repeats: Annotated[int | None, typer.Option(min=1, max=10, help="Warm repeats after first request")] = None,
    probe_only: Annotated[bool, typer.Option(help="Read-only probe; skip model tests")] = False,
):
    """Run the hardware probe and three sequential GPU smoke tests (no downloads)."""
    console = Console()
    try:
        settings, root = load_config(config)
        if pdf:
            settings.doctor.pdf = str(pdf.resolve())
        if page:
            settings.doctor.page = page
        if reference:
            settings.tts.reference = str(reference.resolve())
        if voice_consent:
            settings.doctor.consent = True
        if repeats:
            settings.doctor.repeats = repeats
        report = run_doctor(settings, root, probe_only=probe_only)
    except Exception as e:
        console.print(f"[red]doctor failed:[/red] {e}")
        raise typer.Exit(1)
    table = Table("Check", "Result")
    for name, value in report["hardware"]["commands"].items():
        table.add_row(name, "available" if value["available"] and value["returncode"] == 0 else value["output"])
    for name, value in report["tests"].items():
        table.add_row(name, value["status"] + (": " + value["error"] if "error" in value else ""))
    console.print(table)
    console.print(f"Artifacts: {report['artifacts']}")
    console.print(f"Overall: {report['status']}")
    if report.get("error"):
        console.print(report["error"])
    if report["status"] not in ("pass", "probe_only"):
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
