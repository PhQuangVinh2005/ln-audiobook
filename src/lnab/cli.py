"""CLI entry point; application logic remains shared with future clients."""
import json
from pathlib import Path
from typing import Annotated

from rich.console import Console
from rich.table import Table
import typer

from lnab.application import (analyze_book, benchmark_context, cancel_job, diagnose, get_status, import_book, list_books, translate_literary,
                              authorize_model_provider, evaluate_attribution_gold, list_jobs, migrate_book, process_book, review_book, score_attribution,
                              submit_job, work_jobs)
from lnab.config import load_config, resolve

app = typer.Typer(no_args_is_help=True, help="Local reading-first translation and approved audiobook pipeline.")
review_app = typer.Typer(help="Review chapter history and import marked Markdown edits.")
app.add_typer(review_app, name="review")
secrets_app = typer.Typer(help="Persistent private provider credentials (never printed).")
app.add_typer(secrets_app, name="secrets")
config_app = typer.Typer(help="Persistent non-secret local runtime overrides.")
app.add_typer(config_app, name="config")


@config_app.command("set")
def config_set(path: str, value: str):
    """Set a dotted non-secret setting, e.g. tts.rhythm.trim_pad_ms 30."""
    import yaml
    from lnab.application import update_local_overrides
    try:
        keys = path.split(".")
        if not keys or any(not k or not k.replace("_", "").replace("-", "").isalnum() for k in keys):
            raise ValueError("Invalid dotted setting path")
        changes = yaml.safe_load(value)
        for key in reversed(keys):
            changes = {key: changes}
        update_local_overrides(Path.cwd(), changes)
        typer.echo(f"{path}: saved locally; applies to the next render")
    except (ValueError, OSError, yaml.YAMLError):
        typer.echo("Local setting update rejected; details redacted.")
        raise typer.Exit(1) from None


@secrets_app.command("set")
def secrets_set(name: str, stdin: Annotated[bool, typer.Option("--stdin")] = False):
    """Hidden prompt, or one key line on stdin. No --value argument."""
    import getpass
    import sys
    from lnab.application import manage_secrets
    try:
        if stdin:
            if sys.stdin.isatty():
                raise ValueError("--stdin requires piped input")
            value = sys.stdin.read().rstrip("\r\n")
        else:
            if not sys.stdin.isatty():
                raise ValueError("Use --stdin for piped input")
            value = getpass.getpass(f"{name}: ")
        manage_secrets(Path.cwd(), "set", name=name, value=value)
        typer.echo(f"{name}: saved privately")
    except (ValueError, OSError):
        typer.echo("Secret update failed; check name, input and file permissions. Details redacted.")
        raise typer.Exit(1) from None


@secrets_app.command("list")
def secrets_list():
    """Display only names, presence, source and a masked suffix."""
    from lnab.application import manage_secrets
    try:
        typer.echo(json.dumps(manage_secrets(Path.cwd(), "list"), indent=2))
    except (ValueError, OSError):
        typer.echo("Cannot list credential statuses; details redacted.")
        raise typer.Exit(1) from None


@secrets_app.command("unset")
def secrets_unset(name: str):
    """Remove the local entry; an environment fallback may still be set."""
    from lnab.application import manage_secrets
    try:
        result = manage_secrets(Path.cwd(), "unset", name=name)
        typer.echo(f"{name}: {'removed' if result['removed'] else 'not in local store'}")
    except (ValueError, OSError):
        typer.echo("Cannot remove local credential; details redacted.")
        raise typer.Exit(1) from None


@app.callback()
def main():
    """LN-Audiobook: local, private, reading first."""


@app.command()
def glossary_run(
    book: str,
    run: Annotated[str, typer.Option(help="New isolated V3.3 run ID")],
    operation: Annotated[str, typer.Option(help="prepare (CPU), run, or status")] = "run",
    chapters: Annotated[str, typer.Option()] = "1-3",
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
):
    """Adaptive private series glossary; frozen volume-1 chapters 1–3, no P7."""
    from lnab.application import run_glossary_experiment
    try:
        settings, root = load_config(config)
        result = run_glossary_experiment(book, settings, root, work or resolve(root, settings.paths.work),
                                        run_id=run, operation=operation, chapters=chapters)
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception as exc:
        typer.echo(f"glossary-run failed: {exc}")
        raise typer.Exit(1)


@app.command()
def doctor(
    config: Annotated[Path, typer.Option(help="Repository-relative settings")] = Path("config/default.yaml"),
    pdf: Annotated[Path | None, typer.Option(help="Private book PDF used only for a smoke page")] = None,
    page: Annotated[int | None, typer.Option(min=1, help="Physical PDF page, 1-based")] = None,
    voice: Annotated[str | None, typer.Option(help="Preset voice name for the smoke test")] = None,
    voice_consent: Annotated[bool, typer.Option(help="Confirm consent for the preset voice test")] = False,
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
        if voice:
            settings.tts.voice = voice
        if voice_consent:
            settings.doctor.consent = True
        if repeats:
            settings.doctor.repeats = repeats
        report = diagnose(settings, root, probe_only=probe_only)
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
def migrate(
    book: str,
    operation: Annotated[str, typer.Option(help="dry-run, apply, rollback or show")] = "dry-run",
    chapters: Annotated[str, typer.Option(help="V1 scope: chapters 1-3 only")] = "1-3",
    migration_id: Annotated[str | None, typer.Option(help="Exact dry-run ID for apply/rollback")] = None,
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
):
    """Inspect/apply rich-source migration, or restore its scoped source snapshot; no inference."""
    try:
        settings, root = load_config(config)
        result = migrate_book(book, settings, root, work or resolve(root, settings.paths.work),
                              chapters=chapters, operation=operation, migration_id=migration_id)
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
        if result["status"] == "conflict":
            raise typer.Exit(1)
    except typer.Exit:
        raise
    except Exception as exc:
        typer.echo(f"migrate failed: {exc}")
        raise typer.Exit(1)


@app.command()
def volume_run(
    book: str,
    run: Annotated[str, typer.Option(help="Stable private run/event ID")],
    regenerate: Annotated[bool, typer.Option(help="Explicit authorized STALE rerun")] = False,
    chapters: Annotated[str | None, typer.Option(help="P2-P7 and export only, e.g. 1,3-5; E1/E1b cover the whole volume")] = None,
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
    model_role: Annotated[list[str] | None, typer.Option(help="ROLE=registry-id; repeatable")] = None,
    model_run_id: Annotated[str | None, typer.Option(help="Stable cost-ledger ID for API stop/resume")] = None,
    model_cost_cap: Annotated[str | None, typer.Option(help="Explicit maximum API cost in USD")] = None,
):
    """Queue the full unattended E1→P7 TEXT run. Never approve or generate audio."""
    from lnab.application import submit_volume_text
    try:
        settings, root = load_config(config)
        typer.echo(json.dumps(submit_volume_text(
            book, settings, root, work or resolve(root, settings.paths.work), run_id=run,
            regenerate=regenerate, chapters=chapters, model_roles=model_role or (),
            model_run_id=model_run_id, model_cost_cap=model_cost_cap), indent=2))
    except Exception as exc:
        typer.echo(f"volume run not queued: {exc}")
        raise typer.Exit(1)


@app.command()
def run_control(
    operation: str,
    run: Annotated[str, typer.Option()],
    work: Annotated[Path, typer.Option()] = Path("work"),
):
    """Request safe pause, or requeue the same failed/paused volume run."""
    from lnab.application import control_volume_run
    result = control_volume_run(work.resolve(), run, operation)
    typer.echo(json.dumps({k: result[k] for k in ("id", "status")}, indent=2))


@app.command()
def watchdog(
    run: Annotated[str, typer.Option(help="Private run ID to supervise")],
    book: Annotated[str, typer.Option(help="Book ID for progress/reporting")],
    unit: Annotated[str, typer.Option(help="Worker systemd user unit")] = "lnab-v34",
    interval: Annotated[int, typer.Option(min=10, help="Seconds between checks")] = 60,
    max_fixes: Annotated[int, typer.Option(min=0, max=2, help="Headless autofix limit; 0 disables it")] = 2,
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
):
    """Detached supervisor: restart owned work, pause for foreign/disk, bounded autofix."""
    from lnab.storage import validate_id
    from lnab.volume_run import report_phase
    from lnab.watchdog import Supervisor
    settings, root = load_config(config)
    validate_id(run)
    work = (work or resolve(root, settings.paths.work)).resolve()
    supervisor = Supervisor(work=work, run_id=run, book=book, unit=unit, root=root,
                            phase=report_phase(work, run), interval=interval, max_fixes=max_fixes)
    typer.echo(json.dumps(supervisor.run(), indent=2))


@app.command()
def timings(
    run: Annotated[str | None, typer.Option(help="Private run ID")] = None,
    book: Annotated[str | None, typer.Option()] = None,
    work: Annotated[Path, typer.Option()] = Path("work"),
):
    """Read partial append-only events: stage/chapter times, tokens, rates and ETA."""
    from lnab.tracing import timings as summarize
    if not run and not book:
        raise typer.BadParameter("Specify --run or --book")
    typer.echo(json.dumps(summarize(work.resolve(), run_id=run, book=book), indent=2))


@app.command()
def fixed_eval(
    operation: Annotated[str, typer.Argument(help="freeze or run")],
    book: Annotated[str | None, typer.Option(help="Book ID for read-only input freeze")] = None,
    targets: Annotated[Path | None, typer.Option(help="Private JSON map of target IDs to reason tags")] = None,
    run_id: Annotated[str, typer.Option(help="R0, R0b or R1; no R2")] = "R0",
    model: Annotated[str, typer.Option(help="Local model registry ID")] = "qwen-local",
    context: Annotated[int, typer.Option(help="Measured shared context: 32768, 24576 or 16384")] = 32768,
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
):
    """Freeze private V3 inputs or run isolated P3-P6; no P7, approvals or audio."""
    from lnab.application import freeze_fixed_evaluation, run_fixed_evaluation
    try:
        settings, root = load_config(config)
        work = work or resolve(root, settings.paths.work)
        if operation == "freeze" and book and targets:
            result = freeze_fixed_evaluation(book, settings, root, work, json.loads(targets.read_text()))
        elif operation == "run":
            full = run_fixed_evaluation(settings, root, work, run_id=run_id, model_id=model, context=context)
            result = {k: full[k] for k in ("targets", "budget", "passes", "repairs", "repairs_accepted")}
        else:
            raise ValueError("Use freeze --book ID --targets private.json, or run")
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception as exc:
        typer.echo(f"fixed eval failed: {exc}")
        raise typer.Exit(1)


@app.command()
def benchmark_context_window(
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
    repeats: Annotated[int, typer.Option(min=1, max=5, help="Warm repetitions after first request")] = 2,
    fresh: Annotated[bool, typer.Option(help="Explicit new measurement; default resumes/reuses identity")] = False,
    thinking: Annotated[bool, typer.Option(help="Separate bounded analysis-only thinking probe")] = True,
):
    """Measure text-only 8k/16k/32k profiles sequentially; never change book revisions."""
    try:
        settings, root = load_config(config)
        result = benchmark_context(settings, root, work or resolve(root, settings.paths.work),
                                   repeats=repeats, fresh=fresh, thinking=thinking)
        typer.echo(json.dumps({"status": result["status"], "cached": result["cached"],
                               "artifacts": result["artifacts"], "selected": result["selected"]}, indent=2))
        if result["status"] != "pass":
            raise typer.Exit(1)
    except typer.Exit:
        raise
    except Exception as exc:
        typer.echo(f"context benchmark failed: {exc}")
        raise typer.Exit(1)


@app.command()
def analyze(
    book: str,
    chapters: Annotated[str, typer.Option(help="P2 chapters, V2 limited to 1-3")] = "1-3",
    action: Annotated[str, typer.Option(help="run, scenes, enrich, analyze")] = "run",
    regenerate: Annotated[bool, typer.Option(help="Explicitly regenerate STALE v2 analysis only")] = False,
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
    model_role: Annotated[list[str] | None, typer.Option(help="ROLE=registry-id; repeatable")] = None,
    model_window: Annotated[list[str] | None, typer.Option(help="Manual UNIT/WINDOW=registry-id")] = None,
    model_run_id: Annotated[str | None, typer.Option(help="Stable cost-ledger ID for API stop/resume")] = None,
    model_cost_cap: Annotated[str | None, typer.Option(help="Explicit maximum API cost in USD")] = None,
):
    """P1 -> whole-volume English E1 -> chapter P2; never translate, approve or generate audio."""
    try:
        settings, root = load_config(config)
        result = analyze_book(book, settings, root, work or resolve(root, settings.paths.work),
                               chapters=chapters, action=action, explicit=regenerate,
                               model_roles=model_role or (), model_windows=model_window or (),
                               model_run_id=model_run_id, model_cost_cap=model_cost_cap)
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception as exc:
        typer.echo(f"analysis failed: {exc}")
        raise typer.Exit(1)


@app.command()
def translate_v2(
    book: str,
    chapters: Annotated[str, typer.Option(help="V3 scope: ordered chapters 1-3")] = "1-3",
    explicit: Annotated[bool, typer.Option(help="Explicitly regenerate changed V3 inputs, never upstream P2")] = False,
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
):
    """P3/P4/P5/P6/P7 candidates, preserving current revisions and approval."""
    try:
        settings, root = load_config(config)
        result = translate_literary(book, settings, root, work or resolve(root, settings.paths.work),
                                   chapters=chapters, explicit=explicit)
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception as exc:
        typer.echo(f"literary translation failed: {exc}")
        raise typer.Exit(1)


@app.command()
def models_authorize_provider(
    model: str,
    confirm_paid: Annotated[bool, typer.Option(help="Explicit user consent for paid provider calls")] = False,
    confirm_data_policy: Annotated[bool, typer.Option(help="User accepts sending private book data under provider policy")] = False,
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
):
    """Record provider consent only after asking the user. Does not send a request."""
    try:
        settings, root = load_config(config)
        result = authorize_model_provider(settings, root, work or resolve(root, settings.paths.work), model,
            confirm_paid=confirm_paid, confirm_data_policy=confirm_data_policy)
        typer.echo(json.dumps(result))
    except Exception as exc:
        typer.echo(f"provider consent not recorded: {exc}")
        raise typer.Exit(1)


@app.command()
def attribution_score(
    path: Annotated[Path, typer.Argument(help="Private attribution-check.md with user ticks")],
    complete: Annotated[bool, typer.Option(help="Confirm every item reviewed; blank means incorrect")] = False,
):
    """Score joint speaker/addressee correctness; never approve a chapter."""
    try:
        typer.echo(json.dumps(score_attribution(path, complete=complete), indent=2))
    except Exception as exc:
        typer.echo(f"attribution score failed: {exc}")
        raise typer.Exit(1)


@app.command()
def attribution_regression(
    book: str,
    gold: Annotated[Path, typer.Option()] = Path("work/v2/attribution-gold.yaml"),
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
):
    """Read current P2 and a private user regression set; never infer or approve."""
    try:
        settings, root = load_config(config)
        result = evaluate_attribution_gold(book, settings, root, work or resolve(root, settings.paths.work), gold)
        typer.echo(json.dumps(result, indent=2))
    except Exception as exc:
        typer.echo(f"attribution regression failed: {exc}")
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
        result = get_status(work, book, settings=settings, root=root) if book else {"books": list_books(work)}
        result["queue"] = list_jobs(work, book)
        if json_output:
            typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
        elif book:
            console.print(f"{book}: {result['book']['title']}")
            table = Table("Unit", "Stage", "Status", "Attempts", "Counts / error")
            for job in result["jobs"]:
                table.add_row(job["unit"], job["stage"], job["status"], str(job["attempt"]),
                              job["error"] or str(job["progress"] or job["counts"]))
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
        if not json_output and result["queue"]:
            queued = Table("Queue job", "Book", "Status", "Attempt", "Error")
            for row in result["queue"]:
                queued.add_row(row["id"], row["book"], row["status"],
                               str(row["attempt"]), row["error"] or "")
            console.print(queued)
    except Exception as exc:
        console.print(f"status failed: {exc}")
        raise typer.Exit(1)


def process_command(book, chapters, config, work, action, explicit, queued=False, request_id=None,
                     model_roles=(), model_run_id=None, model_cost_cap=None, run_id=None, rhythm=()):
    try:
        settings, root = load_config(config)
        work = work or resolve(root, settings.paths.work)
        if queued:
            if model_roles or model_run_id or model_cost_cap:
                raise ValueError("Per-run model overrides require synchronous execution; use registry roles for queue")
            if rhythm:
                raise ValueError("Per-render rhythm overrides require synchronous execution; use local rhythm for queue")
            result = submit_job(book, settings, root, work, chapters=chapters, action=action,
                                explicit=explicit, idempotency_key=request_id)
        else:
            overrides = {}
            for item in rhythm or ():
                key, equals, value = item.partition("=")
                if not equals or not value or key in overrides:
                    raise ValueError("Use one value per rhythm override: FIELD=NUMBER")
                overrides[key] = value
            result = process_book(book, settings, root, work,
                                  chapters=chapters, action=action, explicit=explicit,
                                  model_roles=model_roles or (), model_run_id=model_run_id,
                                  model_cost_cap=model_cost_cap, run_id=run_id, rhythm_overrides=overrides)
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception as exc:
        typer.echo(f"{action} failed: {exc}")
        raise typer.Exit(1)


@app.command()
def translate(
    book: str,
    chapters: Annotated[str, typer.Option(help="Ordered chapter numbers/ranges")] = "1",
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
    queue: Annotated[bool, typer.Option("--queue", help="Submit durable job; run a separate worker")] = False,
    request_id: Annotated[str | None, typer.Option(help="Optional idempotency key")] = None,
    model_role: Annotated[list[str] | None, typer.Option(help="ROLE=registry-id; synchronous only")] = None,
    model_run_id: Annotated[str | None, typer.Option()] = None,
    model_cost_cap: Annotated[str | None, typer.Option()] = None,
):
    """Explicitly translate selected chapters; unchanged valid work is reused."""
    process_command(book, chapters, config, work, "translate", True, queue, request_id,
                    model_role, model_run_id, model_cost_cap)


@app.command()
def resume(
    book: str,
    chapters: Annotated[str, typer.Option()] = "1",
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
    queue: Annotated[bool, typer.Option("--queue")] = False,
    request_id: Annotated[str | None, typer.Option()] = None,
    model_role: Annotated[list[str] | None, typer.Option(help="ROLE=registry-id; synchronous only")] = None,
    model_run_id: Annotated[str | None, typer.Option()] = None,
    model_cost_cap: Annotated[str | None, typer.Option()] = None,
):
    """Resume interrupted work, but never regenerate STALE output automatically."""
    process_command(book, chapters, config, work, "resume", False, queue, request_id,
                    model_role, model_run_id, model_cost_cap)


@app.command()
def run(
    book: str,
    chapters: Annotated[str, typer.Option()] = "1",
    regenerate: Annotated[bool, typer.Option(help="Explicitly allow regeneration of STALE work")] = False,
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
    queue: Annotated[bool, typer.Option("--queue")] = False,
    request_id: Annotated[str | None, typer.Option()] = None,
    model_role: Annotated[list[str] | None, typer.Option(help="ROLE=registry-id; synchronous only")] = None,
    model_run_id: Annotated[str | None, typer.Option()] = None,
    model_cost_cap: Annotated[str | None, typer.Option()] = None,
):
    """Run translation then approved audio/export; pause at the human approval gate."""
    process_command(book, chapters, config, work, "run", regenerate, queue, request_id,
                    model_role, model_run_id, model_cost_cap)


@app.command()
def tts(
    book: str,
    chapters: Annotated[str, typer.Option()] = "1",
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
    queue: Annotated[bool, typer.Option("--queue")] = False,
    request_id: Annotated[str | None, typer.Option()] = None,
    run_id: Annotated[str | None, typer.Option(help="Private timings run ID")] = None,
    regenerate: Annotated[bool, typer.Option(help="Explicitly regenerate STALE speech/audio")] = False,
    rhythm: Annotated[list[str] | None, typer.Option(help="Per-render FIELD=NUMBER; repeat as needed")] = None,
):
    """Prepare/synthesize approved chapters; unchanged speech segments are reused."""
    process_command(book, chapters, config, work, "tts", regenerate, queue, request_id, run_id=run_id, rhythm=rhythm)


@app.command()
def export(
    book: str,
    chapters: Annotated[str, typer.Option()] = "1",
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
    queue: Annotated[bool, typer.Option("--queue")] = False,
    request_id: Annotated[str | None, typer.Option()] = None,
    run_id: Annotated[str | None, typer.Option(help="Private timings run ID")] = None,
    regenerate: Annotated[bool, typer.Option(help="Explicitly regenerate a STALE export")] = False,
    rhythm: Annotated[list[str] | None, typer.Option(help="Per-render FIELD=NUMBER; repeat as needed")] = None,
):
    """Export approved audio to M4B/chapters, subtitles, MP3 and QC."""
    process_command(book, chapters, config, work, "export", regenerate, queue, request_id, run_id=run_id, rhythm=rhythm)


@app.command()
def worker(
    once: Annotated[bool, typer.Option(help="Claim at most one job, then exit")] = False,
    drain: Annotated[bool, typer.Option(help="Process queue until empty, then exit")] = False,
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
    run: Annotated[str | None, typer.Option(help="Claim only the job belonging to this volume run")] = None,
):
    """Run persistent jobs outside the UI; otherwise continue until Ctrl-C."""
    try:
        settings, root = load_config(config)
        result = work_jobs(work or resolve(root, settings.paths.work), once=once, drain=drain, run_id=run)
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
        if any(o["status"] == "FAILED" for o in result["outcomes"]):
            raise typer.Exit(1)
    except typer.Exit:
        raise
    except Exception as exc:
        typer.echo(f"worker failed: {exc}")
        raise typer.Exit(1)


@app.command()
def cancel(
    job: str,
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
):
    """Cancel a queued job immediately, or a running job at its next safe checkpoint."""
    try:
        settings, root = load_config(config)
        result = cancel_job(work or resolve(root, settings.paths.work), job)
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception as exc:
        typer.echo(f"cancel failed: {exc}")
        raise typer.Exit(1)


def _chapter_argument(value, option):
    if value is None and option is None:
        raise ValueError("Specify a chapter, for example --chapter c001")
    raw = str(option if option is not None else value).strip()
    if raw.lower().startswith("c"):
        raw = raw[1:]
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError("Chapter must be a positive number such as 1 or c001")
    return int(raw)


def review_command(book, chapter, config, work, operation, chapter_option=None):
    try:
        number = _chapter_argument(chapter, chapter_option)
        settings, root = load_config(config)
        result = review_book(book, number, settings, root, work or resolve(root, settings.paths.work),
                             operation=operation)
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception as exc:
        typer.echo(f"review {operation} failed: {exc}")
        raise typer.Exit(1)


@review_app.command("show")
def review_show(book: str, chapter: Annotated[str | None, typer.Argument()] = None,
                config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
                work: Annotated[Path | None, typer.Option()] = None,
                chapter_option: Annotated[str | None, typer.Option("--chapter")] = None):
    """Show current revision, approval, history and translation warnings."""
    review_command(book, chapter, config, work, "show", chapter_option)


@review_app.command("import")
def review_import(book: str, chapter: Annotated[str | None, typer.Argument()] = None,
                  config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
                  work: Annotated[Path | None, typer.Option()] = None,
                  chapter_option: Annotated[str | None, typer.Option("--chapter")] = None):
    """Import edited Vietnamese/English Markdown as a new revision; no inference."""
    review_command(book, chapter, config, work, "import", chapter_option)


@review_app.command("bridge")
def review_bridge(book: str,
                  chapters: Annotated[str, typer.Option(help="Ordered chapters/ranges")] = "1-10",
                  config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
                  work: Annotated[Path | None, typer.Option()] = None):
    """Adopt verified V3.2/V3.4 candidates as unapproved chapter revisions."""
    from lnab.application import bridge_book
    try:
        settings, root = load_config(config)
        result = bridge_book(book, settings, root, work or resolve(root, settings.paths.work),
                             chapters=chapters)
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception as exc:
        typer.echo(f"review bridge failed: {exc}")
        raise typer.Exit(1)


@app.command()
def approve(book: str, chapter: Annotated[str | None, typer.Argument()] = None,
            config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
            work: Annotated[Path | None, typer.Option()] = None,
            chapter_option: Annotated[str | None, typer.Option("--chapter")] = None):
    """Explicitly approve the current revision for audio; print later STALE range."""
    review_command(book, chapter, config, work, "approve", chapter_option)


@app.command("ui")
def ui_command(
    port: Annotated[int, typer.Option(min=1024, max=65535)] = 8765,
    browser: Annotated[bool, typer.Option(help="Open the page in the default browser")] = True,
    config: Annotated[Path, typer.Option()] = Path("config/default.yaml"),
    work: Annotated[Path | None, typer.Option()] = None,
):
    """Local web page: run jobs, read along with audio, edit, approve, settings and keys."""
    try:
        from lnab.ui.server import serve
    except ModuleNotFoundError as exc:
        typer.echo(f"UI needs {exc.name}: pip install -e '.[ui]'")
        raise typer.Exit(1) from None
    serve(config, work, port=port, open_browser=browser)


if __name__ == "__main__":
    app()
