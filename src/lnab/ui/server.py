"""Local web UI server. Loopback only; every change goes through lnab.application."""
from datetime import datetime
import fcntl
import hmac
import io
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import uuid

from fastapi import Body, FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from lnab import application
from lnab.cache import BlockedWork, StaleWork
from lnab.config import RhythmSettings, load_config, resolve
from lnab.local_config import LocalOverrides
from lnab.providers.registry import load_registry
from lnab.queue import Queue
from lnab.storage import ArtifactConflict, BookPaths, validate_id
from lnab.ui import library

STATIC = Path(__file__).parent / "static"
LOOPBACK = {"127.0.0.1", "localhost", "[::1]"}

# Every setting the page may change: (path, label, kind, options, help, what it costs to apply).
# Kinds: number (min, max, step), choice (values filled at request time).
SETTINGS = (
    ("Giọng đọc", (
        ("tts.voice", "Giọng", "voice", None, "", "tts"),
        ("tts.rhythm.tempo", "Tốc độ đọc", "number", (.7, 1.4, .01), "1 là tốc độ gốc. Giữ nguyên cao độ.", "export"),
    )),
    ("Khoảng nghỉ (mili giây)", (
        ("tts.rhythm.clause_gap_ms", "Giữa hai vế câu", "number", (0, 2000, 10), "", "export"),
        ("tts.rhythm.sentence_gap_ms", "Giữa hai câu", "number", (0, 3000, 10), "", "export"),
        ("tts.rhythm.paragraph_gap_ms", "Giữa hai đoạn", "number", (0, 5000, 10), "", "export"),
        ("tts.rhythm.scene_break_gap_ms", "Khi chuyển cảnh", "number", (0, 10000, 50), "", "export"),
    )),
    ("Âm lượng và phụ đề", (
        ("tts.rhythm.target_lufs", "Độ to (LUFS)", "number", (-30, -10, .5), "Gần 0 hơn là to hơn.", "export"),
        ("audio.subtitle_max_chars", "Độ dài phụ đề (ký tự)", "number", (0, 400, 1),
         "0 là mỗi câu đọc một phụ đề. 84 vừa hai dòng.", "export"),
    )),
    ("Cách chia câu để đọc", (
        ("tts.rhythm.min_chunk_chars", "Câu ngắn hơn sẽ được gộp (ký tự)", "number", (1, 200, 1), "", "tts"),
        ("tts.rhythm.max_chunk_chars", "Câu dài hơn sẽ được tách (ký tự)", "number", (80, 400, 1), "", "tts"),
    )),
    ("Model dịch", (
        ("registry.roles.analysis.model", "Phân tích", "model", None, "Trích nhân vật, gán người nói, tóm tắt.", "text"),
        ("registry.roles.translation.model", "Dịch", "model", None, "", "text"),
        ("translate.refine", "Biên tập lại toàn bộ (P5)", "toggle", None,
         "Thêm một lượt gọi model cho mọi đoạn. Kiểm tra và sửa lỗi vẫn chạy khi tắt.", "text"),
        ("registry.roles.refine.model", "Biên tập và sửa lỗi", "model", None, "", "text"),
    )),
)
FIELDS = {field[0]: field for _, fields in SETTINGS for field in fields}


def dig(data, path):
    for key in path.split("."):
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def worker_alive(work):
    lock = work / ".worker.lock"
    if not lock.is_file():
        return False
    with lock.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(stream, fcntl.LOCK_UN)
    return False


def start_worker(work, config):
    """Detached: closing the page or the UI server never stops a running job."""
    if worker_alive(work):
        return False
    with (work / "worker.log").open("ab") as log:
        subprocess.Popen([sys.executable, "-m", "lnab.cli", "worker", "--drain", "--work", str(work),
                          "--config", str(config)], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                         cwd=config.parent.parent, start_new_session=True)
    return True


def create_app(config: Path, work: Path | None = None, *, token: str | None = None, launch=start_worker) -> FastAPI:
    config = Path(config).resolve()
    settings, root = load_config(config)
    base = (work or resolve(root, settings.paths.work)).resolve()
    token = token or secrets.token_urlsafe(24)
    app = FastAPI(title="ln-audiobook", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.token = token

    def current():
        return load_config(config)[0]  # Settings may change between requests.

    def space(name):
        found = library.workspaces(base)
        if name not in found:
            raise ValueError(f"Unknown library: {name}")
        return found[name]

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # DNS rebinding and other sites' forms must not reach a local tool that can spend money.
        host = re.sub(r":\d+$", "", request.headers.get("host", ""))
        if host not in LOOPBACK:
            return JSONResponse({"error": "Chỉ mở được từ chính máy này."}, 403)
        if request.method not in {"GET", "HEAD"} and not hmac.compare_digest(
                request.headers.get("x-lnab-token", "").encode(), token.encode()):
            return JSONResponse({"error": "Trang đã cũ. Tải lại trang rồi thử lại."}, 403)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "media-src 'self' blob:; frame-ancestors 'none'")
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if not request.url.path.endswith("/audio"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def failure(kind, status):
        async def handler(request, exc):
            message = str(exc) or type(exc).__name__
            if "Another process is updating this library" in message:
                message = "Thư viện này đang có việc chạy. Đợi việc đó xong, hoặc tạm dừng, rồi thử lại."
            return JSONResponse({"error": message, "kind": kind}, status)
        return handler
    for error, kind, status in ((ArtifactConflict, "conflict", 409), (StaleWork, "stale", 409),
                                (BlockedWork, "blocked", 409), (FileNotFoundError, "missing", 404),
                                (ValueError, "invalid", 400), (RuntimeError, "busy", 409)):
        app.add_exception_handler(error, failure(kind, status))

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8").replace("{{token}}", token)

    @app.get("/api/library")
    def show_library():
        return {"libraries": [{"id": name, "books": library.books(path)}
                              for name, path in library.workspaces(base).items()]}

    @app.get("/api/{ws}/books/{book}")
    def show_book(ws: str, book: str):
        return library.book(space(ws), book)

    @app.get("/api/{ws}/books/{book}/chapters/{number}")
    def show_chapter(ws: str, book: str, number: int):
        return library.chapter(space(ws), book, number, current())

    def media(ws, book, name, kind):
        path = BookPaths(space(ws), book).path(f"out/{name}")
        if not path.is_file():
            raise FileNotFoundError("Chưa có file này. Xuất audio trước.")
        return path, kind

    @app.get("/api/{ws}/books/{book}/chapters/{number}/audio")
    def play(ws: str, book: str, number: int):
        path, kind = media(ws, book, f"ch{number:03d}.m4b", "audio/mp4")
        return FileResponse(path, media_type=kind)

    @app.get("/api/{ws}/books/{book}/download/{name}")
    def download(ws: str, book: str, name: str):
        if not re.fullmatch(r"(?:ch\d{3}|book)\.(?:m4b|mp3|srt|vtt)|ch\d{3}\.vi\.(?:md|txt)", name):
            raise ValueError("Unknown download")
        path, kind = media(ws, book, name, "application/octet-stream")
        return FileResponse(path, media_type=kind, filename=f"{book}-{name}")

    # --- Reading: adopt, edit, approve -------------------------------------------------

    @app.post("/api/{ws}/books/{book}/chapters/{number}/adopt")
    def adopt(ws: str, book: str, number: int):
        """New translation becomes the reading text, always unapproved."""
        return application.bridge_book(book, current(), root, space(ws), chapters=str(number))["chapters"][number]

    @app.post("/api/{ws}/books/{book}/chapters/{number}/edit")
    def edit(ws: str, book: str, number: int, changes: dict[str, str] = Body(), revision: str = Body()):
        return application.edit_segments(book, number, current(), root, space(ws), changes, base_revision=revision)

    @app.post("/api/{ws}/books/{book}/chapters/{number}/approve")
    def approve(ws: str, book: str, number: int, revision: str = Body(embed=True)):
        """Only the revision shown on the page can be approved, and only by this explicit request."""
        work = space(ws)
        shown = application.review_book(book, number, current(), root, work)
        if (shown["head"] or {}).get("revision") != revision:
            raise ArtifactConflict("This chapter changed since the page was loaded; reload before approving")
        return application.review_book(book, number, current(), root, work, operation="approve")

    @app.post("/api/{ws}/books/{book}/chapters/{number}/tempo")
    def sentence_tempo(ws: str, book: str, number: int, chunk: str = Body(), tempo: float | None = Body(None)):
        return application.set_sentence_tempo(book, number, current(), root, space(ws), chunk, tempo)

    @app.post("/api/{ws}/books/{book}/chapters/{number}/preview")
    def preview(ws: str, book: str, number: int, chunk: str = Body(), count: int = Body(6),
                rhythm: dict = Body(default_factory=dict)):
        """A few cached sentences with trial speed/pauses. CPU only; saves nothing."""
        from lnab.audio import tempo
        from lnab.audio.rhythm import assemble
        paths = BookPaths(space(ws), book)
        manifest = json.loads(paths.path(f"tts/ch{number:03d}/manifest.json").read_text())["audio"]
        trial = current().tts.rhythm.overridden(rhythm)
        start = next((i for i, r in enumerate(manifest) if r["id"] == chunk), 0)
        rows = [dict(r, path=str(paths.path(r["path"]))) for r in manifest[start:start + min(max(count, 1), 20)]
                if r.get("path")]
        ffmpeg = shutil.which("ffmpeg") or str(Path(sys.executable).parent / "ffmpeg")
        with tempfile.TemporaryDirectory(prefix="lnab-preview-") as folder:
            tempo.apply(rows, ffmpeg=ffmpeg, scratch=folder, book=trial.tempo,
                        overrides=tempo.effective_overrides(paths, number, manifest))
            target = Path(folder) / "preview.wav"
            assemble(rows, target, trial.dsp())
            return Response(io.BytesIO(target.read_bytes()).getvalue(), media_type="audio/wav")

    # --- People, address and terms: explicit decisions, used by later translation -------

    def decide(ws, book, operation, **values):
        application.edit_knowledge(book, current(), root, space(ws), operation, **values)
        return library.people(space(ws), book)

    @app.get("/api/{ws}/books/{book}/people")
    def show_people(ws: str, book: str):
        return library.people(space(ws), book)

    @app.post("/api/{ws}/books/{book}/address")
    def save_address(ws: str, book: str, from_id: str = Body(), to_id: str = Body(), self_term: str = Body(""),
                     other_term: str = Body(""), id: str | None = Body(None), status: str = Body("approved")):
        return decide(ws, book, "address", from_id=from_id, to_id=to_id, self_term=self_term,
                      other_term=other_term, identifier=id, status=status)

    @app.post("/api/{ws}/books/{book}/characters/{identifier}")
    def save_character(ws: str, book: str, identifier: str, status: str | None = Body(None),
                       narration: str | None = Body(None), inner_self: str | None = Body(None)):
        return decide(ws, book, "character", identifier=identifier, status=status, narration=narration,
                      inner_self=inner_self)

    @app.post("/api/{ws}/books/{book}/glossary")
    def save_term(ws: str, book: str, source: list[str] = Body(), vi: str = Body()):
        return decide(ws, book, "term", sources=source, rendering=vi)

    @app.delete("/api/{ws}/books/{book}/glossary")
    def remove_term(ws: str, book: str, source: str = Body(embed=True)):
        return decide(ws, book, "remove_term", source=source)

    # --- Jobs --------------------------------------------------------------------------

    @app.post("/api/{ws}/books/{book}/audio-jobs")
    def make_audio(ws: str, book: str, chapters: list[int] = Body(), action: str = Body(), together: bool = Body(False)):
        """tts+export of approved chapters. The click is the explicit request STALE work needs."""
        if action not in {"run", "export"}:
            raise ValueError("Unsupported audio action")
        work, jobs = space(ws), []
        numbers = sorted(set(chapters))
        waiting = [c["number"] for c in library.book(work, book)["chapters"]
                   if c["number"] in numbers and not c["approved"]]
        if waiting or not numbers:
            raise BlockedWork(f"Chương chưa được duyệt: {', '.join(map(str, waiting)) or 'chưa chọn chương'}")
        for group in ([numbers] if together else [[n] for n in numbers]):
            jobs.append(application.submit_job(book, current(), root, work, chapters=",".join(map(str, group)),
                                               action=action, explicit=True, idempotency_key="ui-" + uuid.uuid4().hex))
        launch(work, config)
        return {"jobs": jobs}

    @app.get("/api/{ws}/books/{book}/estimate")
    def estimate(ws: str, book: str, chapters: str):
        return library.estimate(library.workspaces(base), space(ws), book, application.chapter_numbers(chapters))

    def remote_models():
        registry = load_registry(root / current().models_registry)
        models = {r.model: registry.entry(r.model) for r in registry.roles.values()}
        return [m for m in models.values() if m.provider not in {"llamacpp", "local_openai"}]

    def consent(work, model):
        from lnab.providers.safety import ProviderApprovalRequired, require_consent
        try:
            require_consent(work / "model-permissions.json", model)
            return True
        except ProviderApprovalRequired:
            return False

    @app.get("/api/{ws}/translation-setup")
    def translation_setup(ws: str):
        work, registry = space(ws), load_registry(root / current().models_registry)
        return {"roles": {k: v.model for k, v in registry.roles.items()},
                "remote": [{"id": m.id, "name": m.model_name, "data_policy": m.data_policy, "url": m.base_url,
                            "price": m.cost_per_million.model_dump(mode="json"), "allowed": consent(work, m)}
                           for m in remote_models()]}

    @app.post("/api/{ws}/consent")
    def allow_provider(ws: str, model: str = Body(), confirmed: bool = Body()):
        if confirmed is not True:
            raise ValueError("Cần xác nhận rõ ràng")
        return application.authorize_model_provider(current(), root, space(ws), model,
                                                    confirm_paid=True, confirm_data_policy=True)

    @app.post("/api/{ws}/books/{book}/translate")
    def translate(ws: str, book: str, chapters: list[int] = Body(), cap_usd: float | None = Body(None),
                  regenerate: bool = Body(False)):
        work = space(ws)
        if not chapters:
            raise ValueError("Chưa chọn chương")
        run_id = f"ui-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
        paid = {"model_run_id": run_id, "model_cost_cap": str(cap_usd)} if remote_models() else {}
        if paid and not (cap_usd and cap_usd > 0):
            raise ValueError("Cần đặt trần chi phí cho lần chạy này")
        job = application.submit_volume_text(book, current(), root, work, run_id=run_id, regenerate=regenerate,
                                             chapters=",".join(map(str, sorted(set(chapters)))), **paid)
        launch(work, config)
        return {"run": run_id, **job}

    @app.get("/api/{ws}/activity")
    def activity(ws: str):
        work = space(ws)
        jobs = []
        for row in reversed(library.rows(work / "library.db",
                                         "SELECT * FROM queue_jobs ORDER BY created_at DESC LIMIT 12")):
            request = json.loads(row["request"])
            jobs.append({**{k: row[k] for k in ("id", "book", "status", "error", "created_at", "updated_at",
                                                "cancel_requested")},
                         "action": request["action"], "chapters": request.get("chapters"), "run": request.get("run_id"),
                         "units": library.active_units(work, row["book"]) if row["status"] == "RUNNING" else []})
        return {"worker": worker_alive(work), "jobs": jobs[::-1], "runs": library.runs(work)}

    @app.post("/api/{ws}/worker")
    def wake_worker(ws: str):
        return {"started": launch(space(ws), config)}

    @app.post("/api/{ws}/jobs/{identifier}/cancel")
    def cancel(ws: str, identifier: str):
        return application.cancel_job(space(ws), identifier)

    @app.post("/api/{ws}/runs/{run_id}/{operation}")
    def control(ws: str, run_id: str, operation: str):
        work = space(ws)
        if operation == "resume":
            job = json.loads((work / "runs" / validate_id(run_id) / "job.json").read_text())
            if Queue(work).get(job["id"])["status"] == "CANCELLED" and worker_alive(work):
                raise ValueError("Đợi việc đang chạy dừng hẳn rồi chạy tiếp")
        result = application.control_volume_run(work, run_id, operation)
        if operation == "resume" and result["status"] == "QUEUED":
            launch(work, config)
        return {"status": result["status"]}

    # --- Settings and keys -------------------------------------------------------------

    def voices(settings):
        local = settings.audition or {}
        found = [{"id": key, "engine": "f5", "label": f"{p.get('voice', key)} (F5)"}
                 for key, p in local.get("f5_profiles", {}).items() if p.get("name_mode") == "A"]
        models = local.get("piper", {}).get("models")
        if models and Path(resolve(root, models)).is_dir():
            from lnab.services.piper_engine import discover_piper
            found += [{"id": a.speaker, "engine": "piper", "label": f"{a.speaker} (Piper)"}
                      for a in discover_piper(resolve(root, models)) if a.model]
        return found

    @app.get("/api/settings")
    def show_settings():
        settings = current()
        local = LocalOverrides(root / "config/local.yaml").read()
        registry = load_registry(root / settings.models_registry)
        merged = settings.model_dump() | {"registry": {"roles": {k: {"model": v.model}
                                                                 for k, v in registry.roles.items()}}}
        defaults = load_config(config, use_local=False)[0].model_dump()
        available = voices(settings)
        voice = merged["tts"]["voice"]
        if voice and voice not in {v["id"] for v in available}:
            alias = f"{voice}_A"  # Short alias accepted by the F5 profile resolver.
            merged["tts"]["voice"] = alias if alias in {v["id"] for v in available} else voice
        groups = []
        for title, fields in SETTINGS:
            groups.append({"title": title, "fields": [{
                "path": path, "label": label, "kind": kind, "range": limits, "help": hint, "applies": applies,
                "value": dig(merged, path), "default": dig(defaults, path), "changed": dig(local, path) is not None}
                for path, label, kind, limits, hint, applies in fields]})
        return {"groups": groups, "voices": available,
                "models": [{"id": m.id, "label": m.model_name or m.id,
                            "remote": m.provider not in {"llamacpp", "local_openai"}}
                           for m in registry.models if not m.thinking]}

    @app.post("/api/settings")
    def save_settings(changes: dict = Body()):
        if not changes or set(changes) - set(FIELDS):
            raise ValueError(f"Unknown settings: {sorted(set(changes) - set(FIELDS))}")
        update = {}
        for path, value in changes.items():
            _, _, kind, limits, _, _ = FIELDS[path]
            if kind == "number":
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not limits[0] <= value <= limits[1]:
                    raise ValueError(f"{FIELDS[path][1]}: từ {limits[0]} đến {limits[1]}")
                value = int(value) if isinstance(limits[2], int) else float(value)
            elif kind == "toggle":
                if not isinstance(value, bool):
                    raise ValueError(f"{FIELDS[path][1]}: chỉ bật hoặc tắt")
            elif kind == "voice":
                chosen = next((v for v in voices(current()) if v["id"] == value), None)
                if chosen is None:
                    raise ValueError("Giọng này chưa được cài trên máy")
                update.setdefault("tts", {})["engine"] = chosen["engine"]
            target = update
            *parents, last = path.split(".")
            for key in parents:
                target = target.setdefault(key, {})
            target[last] = value
        application.update_local_overrides(root, update)
        return show_settings()

    @app.get("/api/voices/{key}/sample")
    def voice_sample(key: str):
        local = current().audition or {}
        reference = local.get("f5_profiles", {}).get(key, {}).get("reference", {}).get("path")
        if reference:
            return FileResponse(resolve(root, reference), media_type="audio/wav")
        models = local.get("piper", {}).get("models")
        if models:
            from lnab.services.piper_engine import discover_piper
            for asset in discover_piper(resolve(root, models)):
                if asset.speaker == key and asset.samples:
                    return FileResponse(asset.samples[0], media_type="audio/mpeg")
        raise FileNotFoundError("Giọng này chưa có đoạn nghe thử")

    @app.get("/api/keys")
    def keys():
        return application.manage_secrets(root, "list")

    @app.post("/api/keys/{name}")
    def save_key(name: str, value: str = Body(embed=True)):
        application.manage_secrets(root, "set", name=name, value=value.strip())
        return keys()

    @app.delete("/api/keys/{name}")
    def remove_key(name: str):
        application.manage_secrets(root, "unset", name=name)
        return keys()

    @app.get("/api/rhythm")
    def rhythm():
        return RhythmSettings.model_validate(current().tts.rhythm.model_dump()).model_dump()

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def serve(config, work=None, *, port=8765, open_browser=True):
    import threading
    import uvicorn
    import webbrowser
    app = create_app(config, work)
    if open_browser and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        threading.Timer(1, webbrowser.open, [f"http://127.0.0.1:{port}"]).start()
    print(f"ln-audiobook UI: http://127.0.0.1:{port}  (Ctrl-C to stop; running jobs continue)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
