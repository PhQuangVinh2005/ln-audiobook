"""CLI entry point; application logic remains shared with future clients."""
import json
from pathlib import Path
from typing import Annotated

from rich.console import Console
from rich.table import Table
import typer

from lnab.application import get_status, import_book, list_books
from lnab.config import load_config, resolve
from lnab.doctor import run_doctor

app = typer.Typer(no_args_is_help=True, help="Local novel pipeline — diagnostics and English import.")


@app.callback()
def main():
    """LN-Audiobook: local, private, reading first."""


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


@app.command()
def ingest(
    source: Annotated[Path, typer.Argument(help="PDF/EPUB or server-side folder")],
    book: Annotated[str | None, typer.Option(help="Stable library ID (auto-generated if omitted)")] = None,
    file: Annotated[str | None, typer.Option(help="Filename inside a server folder")] = None,
    series: Annotated[str | None, typer.Option(help="Series ID")] = None,
    volume: Annotated[int | None, typer.Option(min=1, help="Volume order inside the series")] = None,
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option(help="Override private library root")] = None,
):
    """Copy source, clean text, structure chapters and write English Markdown (no inference)."""
    console = Console(markup=False)
    try:
        settings, root = load_config(config)
        result = import_book(source, settings, work or resolve(root, settings.paths.work),
                             book_id=book, filename=file, series_id=series, volume=volume)
        console.print(f"Book: {result['book_id']}")
        for name, stage in result["stages"].items():
            console.print(f"{name}: {'cached' if stage['cached'] else 'done'} {stage['counts']}")
            for warning in stage["warnings"]:
                console.print(f"Warning: {warning}")
        console.print(f"Private artifacts: {result['root']}")
    except Exception as exc:
        console.print(f"ingest failed: {exc}")
        raise typer.Exit(1)


@app.command()
def status(
    book: Annotated[str | None, typer.Argument(help="Book ID; omit to list library")] = None,
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option(help="Override private library root")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Machine-readable progress")] = False,
):
    """Show durable stage state, chapters, flags and artifact conflicts."""
    console = Console(markup=False)
    try:
        settings, root = load_config(config)
        work = (work or resolve(root, settings.paths.work)).expanduser().resolve()
        result = get_status(work, book) if book else {"books": list_books(work)}
        if json_output:
            typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
        elif book:
            console.print(f"{book}: {result['book']['title']}")
            table = Table("Stage", "Status", "Attempts", "Counts / error")
            for job in result["jobs"]:
                table.add_row(job["stage"], job["status"], str(job["attempt"]),
                              job["error"] or str(job["counts"]))
            console.print(table)
            chapters = Table("Chapter", "Title", "Segments", "English Markdown")
            for chapter in result["chapters"]:
                chapters.add_row(str(chapter["chapter"]), chapter["title"],
                                 str(chapter["segments"]), chapter["markdown"])
            console.print(chapters)
            for warning in result["warnings"] + result["integrity"]:
                console.print(f"Warning: {warning}")
            console.print(f"Private artifacts: {result['root']}")
        else:
            table = Table("Book ID", "Title", "Series", "Volume")
            for row in result["books"]:
                table.add_row(row["book_id"], row["title"], row["series_id"] or "",
                              str(row["volume"] or ""))
            console.print(table)
    except Exception as exc:
        console.print(f"status failed: {exc}")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
