"""Bounded automatic code fix for the V3.4 watchdog.

The fixing agent runs headless in a detached escalation. Its changes are only
kept when they touch generic code/tests/docs, pass the full suite, pinned Ruff
and the privacy audit, and are committed to a local autofix branch. It never
pushes, never edits prompts/config/outputs/state, and never approves anything.
"""
import json
import subprocess
import time
from pathlib import Path

from lnab import tracing
from lnab.storage import atomic_write, json_text

ALLOWED_ROOTS = ("src/", "tests/", "docs/")
PROMPT = """You are fixing ONE production bug in this local repository for an unattended run.

Strict limits:
- Fix only generic code under src/, add a regression test under tests/, optionally a short docs note.
- Do NOT change config/ (prompts, models, sampling, budgets, schemas, style, calibre).
- Do NOT edit work/, outputs, state, receipts, jobs or private book data.
- Do NOT delete files, approve/reject anything, touch other volumes, push or commit.
- Keep existing identities of completed chapters unchanged.
- Run: python -m pytest -q ; ruff check . ; then stop.
Return only when the bug is fixed and tests pass. Incident details:
"""


def _git(root, *args, timeout=120):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=timeout)


def dirty_paths(root):
    result = _git(root, "status", "--porcelain")
    rows = []
    for line in result.stdout.splitlines():
        if len(line) > 3:
            rows.append(line[3:].strip().strip('"'))
    return rows


def check_scope(paths):
    bad = [path for path in paths
           if not path.startswith(ALLOWED_ROOTS) or path.startswith("config/")]
    return (not bad, bad)


def incident(work, phase, observation, attempt):
    phase = Path(phase)
    phase.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    events = tracing.read_events(Path(work)/"runs"/observation.get("run_id", "")/"events.jsonl") \
        if observation.get("run_id") else []
    log = Path(work)/"v3.4/worker.log"
    tail = log.read_text(errors="replace").splitlines()[-200:] if log.is_file() else []
    body = [f"# V3.4 code-error incident {stamp}", "",
            f"Attempt: {attempt}", f"Failing unit: {observation.get('active_unit')}",
            f"Active stage: {observation.get('active_stage')}", "",
            "## Traceback tail", "", "```", observation.get("traceback") or "(none)", "```", "",
            "## Last 200 worker.log lines", "", "```", *tail, "```", "",
            "## Last 50 events", "", "```", *[json.dumps(row, ensure_ascii=False) for row in events[-50:]],
            "```", ""]
    path = phase/f"incident-{stamp}.md"
    atomic_write(path, "\n".join(body))
    return path


def _revert(root, before):
    """Restore tracked edits and remove only files the agent created."""
    after = set(dirty_paths(root))
    keep = set(before)
    for path in after - keep:
        target = Path(root)/path
        if target.is_file():
            target.unlink()
    _git(root, "checkout", "--", ".")


def verify(root):
    """Run the required gates; return (passed, outputs)."""
    commands = [["python", "-m", "pytest", "-q"], ["ruff", "check", "."]]
    outputs = []
    for command in commands:
        result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=7200)
        outputs.append({"command": " ".join(command), "code": result.returncode,
                        "tail": (result.stdout or result.stderr).splitlines()[-5:]})
        if result.returncode != 0:
            return False, outputs
    audit = root/"environment/privacy_audit.py"
    if audit.is_file():
        result = subprocess.run(["python", str(audit)], cwd=root, capture_output=True, text=True, timeout=600)
        outputs.append({"command": "privacy_audit", "code": result.returncode,
                        "tail": (result.stdout or result.stderr).splitlines()[-5:]})
        if result.returncode != 0:
            return False, outputs
    return True, outputs


def escalate(supervisor, *, attempt, agent=None, verify_fn=verify, runner=subprocess.run):
    """At most two attempts per run; a rejected/unavailable fix means safe stop."""
    root, work, phase = Path(supervisor.root), Path(supervisor.work), Path(supervisor.phase)
    detail = incident(work, phase, supervisor.ops.observe(), attempt)
    if attempt > 2:
        return {"status": "stop", "detail": "autofix limit reached", "incident": str(detail)}
    prompt = PROMPT + str(detail)
    command = agent or ["opencode", "run", "--auto", "--title", f"v3.4 autofix {attempt}", prompt]
    before = dirty_paths(root)
    try:
        runner(command, cwd=root, capture_output=True, text=True, timeout=1800)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"status": "unavailable", "detail": f"{type(exc).__name__}: {exc}", "incident": str(detail)}
    report_prefix = ""
    try:
        report_prefix = str(phase.resolve().relative_to(root.resolve())) + "/"
    except ValueError:
        pass
    changed = [path for path in dirty_paths(root)
               if not (report_prefix and path.startswith(report_prefix))]
    ok, bad = check_scope(changed)
    if not ok or not changed:
        _revert(root, before)
        return {"status": "rejected", "detail": f"out-of-scope or empty change: {bad}",
                "incident": str(detail)}
    passed, outputs = verify_fn(root)
    if not passed:
        _revert(root, before)
        return {"status": "rejected", "detail": "validation failed", "gates": outputs,
                "incident": str(detail)}
    stamp = time.strftime("%Y%m%dT%H%M%S")
    branch = f"autofix/v3.4-{stamp}"
    if _git(root, "checkout", "-b", branch).returncode != 0:
        return {"status": "rejected", "detail": "could not create autofix branch", "incident": str(detail)}
    for path in changed:
        _git(root, "add", path)
    _git(root, "-c", "user.email=autofix@local", "-c", "user.name=autofix", "commit",
         "-m", f"Autofix V3.4 incident {stamp} (local branch, not pushed)")
    receipt = {"status": "fixed", "branch": branch, "attempt": attempt,
               "files": changed, "gates": outputs, "incident": str(detail), "pushed": False}
    atomic_write(phase/"autofix.json", json_text(receipt))
    return receipt
