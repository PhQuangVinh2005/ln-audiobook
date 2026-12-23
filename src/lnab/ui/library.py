"""Read models for the UI. Nothing here writes state, starts inference or approves anything."""
from difflib import SequenceMatcher
from functools import lru_cache
import json
from pathlib import Path
import re
import sqlite3
import unicodedata

from lnab import tracing
from lnab.audio import tempo
from lnab.models import ChapterRecord
from lnab.storage import BookPaths, data_hash, validate_id
from lnab.translation import formatting

TEXT_STAGES = ("p2_analysis", "p4_draft", "p5_refine", "p6_checks", "p7_memory")
MAIN = "main"
WHOLE_BOOK_STAGES = ("e1_extract", "e1_merge", "e1_consolidate")
ASK_FROM_LINES = 5  # Fewer lines in a volume say too little to settle how two people talk; context decides.


def rows(path, sql, values=()):
    """Read-only query; a missing file or table is an empty library, not an error."""
    if not Path(path).is_file():
        return []
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    try:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute(sql, values)]
    except sqlite3.OperationalError as exc:
        if "no such" in str(exc):
            return []
        raise
    finally:
        db.close()


def workspaces(root):
    """The main library plus isolated run folders directly below it. Browsers collapse '.' in URLs, so the main one has a name."""
    found = {MAIN: root}
    for path in sorted(root.glob("*/library.db")):
        if path.parent.name != MAIN and (path.parent / "books").is_dir() and rows(path, "SELECT 1 FROM books LIMIT 1"):
            found[path.parent.name] = path.parent
    return found


def books(work):
    result = []
    for book in rows(work / "library.db", "SELECT * FROM books ORDER BY series_id,volume,book_id"):
        paths = BookPaths(work, book["book_id"])
        if not paths.root.is_dir():
            continue  # Isolated runs copy the catalog but only the books they use.
        numbers = [int(p.stem[2:]) for p in paths.path("segments").glob("ch*.json")]
        heads = rows(paths.path("state.db"), "SELECT * FROM chapter_heads")
        done = rows(paths.path("state.db"), "SELECT unit FROM jobs WHERE stage='p6_checks' AND status='DONE'")
        result.append({"id": book["book_id"], "title": book["title"], "series": book["series_id"],
                       "volume": book["volume"], "chapters": len(numbers), "translated": len(done),
                       "approved": sum(h["approved"] == h["revision"] for h in heads),
                       "audio": len(list(paths.path("out").glob("ch*.m4b")))})
    return result


def _jobs(paths):
    result = {}
    for row in rows(paths.path("state.db"), """SELECT jobs.unit,jobs.stage,jobs.status,jobs.error,jobs.result_json,
            unit_progress.counts AS progress FROM jobs LEFT JOIN unit_progress USING(unit,stage)"""):
        result[row["unit"], row["stage"]] = row
    return result


def _chapter(paths, number):
    path = paths.path(f"segments/ch{number:03d}.json")
    if not path.is_file():
        raise ValueError(f"Unknown chapter: {number}")
    return ChapterRecord.model_validate_json(path.read_text(encoding="utf-8"))


def _heads(paths):
    return {r["chapter"]: r for r in rows(paths.path("state.db"), "SELECT * FROM chapter_heads")}


def _source(paths, number, revision):
    path = paths.path(f"revisions/ch{number:03d}/{revision}.json")
    return (json.loads(path.read_text()).get("translation_source") or {}) if path.is_file() else {}


def _report(paths, number):
    path = paths.path(f"reports/export.ch{number:03d}.json")
    return json.loads(path.read_text()) if path.is_file() else None


def book(work, book_id):
    record = next((b for b in books(work) if b["id"] == validate_id(book_id)), None)
    if record is None:
        raise ValueError(f"Unknown book: {book_id}")
    paths, jobs, heads = BookPaths(work, book_id), None, None
    jobs, heads = _jobs(paths), _heads(paths)
    chapters = []
    for path in sorted(paths.path("segments").glob("ch*.json")):
        number = int(path.stem[2:])
        chapter, unit, head = _chapter(paths, number), path.stem, heads.get(number)

        def status(stage, unit=unit):
            return (jobs.get((unit, stage)) or {}).get("status")
        report = _report(paths, number)
        chapters.append({
            "number": number, "title": chapter.title_en, "segments": len(chapter.segments),
            "stages": {stage: status(stage) for stage in TEXT_STAGES},
            "candidate": status("p6_checks") == "DONE",
            "readable": bool(chapter.segments) and all(s.text_vi for s in chapter.segments),
            "revision": head["revision"] if head else None,
            "approved": bool(head and head["approved"] == head["revision"] and status("approval") == "DONE"),
            "tts": status("tts"), "export": status("export"),
            "audio": paths.path(f"out/{unit}.m4b").is_file(),
            "audio_current": bool(report and head and report.get("revision") == head["revision"]
                                  and status("export") == "DONE"),
            "duration_s": (report or {}).get("assembly", {}).get("duration_s"),
            "error": next((j["error"] for (u, _), j in jobs.items()
                           if u == unit and j["status"] == "FAILED" and j["error"]), None)})
    return {**record, "chapters": chapters, "chapter_count": record["chapters"],
            "extracted": (jobs.get(("v2-e1", "e1_extract")) or {}).get("status") == "DONE"}


def _result(paths, jobs, unit, stage):
    row = jobs.get((unit, stage))
    if not row or row["status"] != "DONE" or not row["result_json"]:
        return None
    relative = next((p for p in json.loads(row["result_json"])["outputs"] if p.endswith("/result.json")), None)
    path = paths.path(relative) if relative else None
    return json.loads(path.read_text()) if path and path.is_file() else None


@lru_cache(maxsize=16)
def _labels(path, stamp):
    import yaml
    data = yaml.load(Path(path).read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    cards = data.get("characters", data) if isinstance(data, dict) else data
    return {c["id"]: c["label"] for c in (cards.values() if isinstance(cards, dict) else cards)
            if isinstance(c, dict) and "id" in c and "label" in c}


def labels(work, series):
    path = work / "series" / (series or "-") / "characters.yaml"
    return _labels(str(path), path.stat().st_mtime_ns) if path.is_file() else {}


def _speech(hint, names):
    """Who speaks to whom, per quote; falls back to the segment's own label."""
    def name(value, description=""):
        return names.get(value) or description or {"narrator": "", "none": "", "unknown": "?",
                                                   "unlisted": "?"}.get(value, value or "")
    pairs = []
    for quote in hint.get("quote_attribution", {}).values():
        if quote.get("type") == "speech":
            pairs.append((name(quote.get("speaker"), quote.get("speaker_description")),
                          name(quote.get("addressee"), quote.get("addressee_description"))))
    if not pairs and hint.get("kind") in {"dialogue", "thought", "message"}:
        pairs = [(name(hint.get("speaker"), hint.get("speaker_description")),
                  name(hint.get("addressee"), hint.get("addressee_description")))]
    return [{"from": a, "to": b} for a, b in dict.fromkeys(pairs)]


def _token(text):
    text = unicodedata.normalize("NFC", text).casefold()
    return re.sub(r"[^\w]+", "", text)


def align_words(text, spoken, duration):
    """Give every displayed word a time. ASR words anchor it; the rest is spread by length.

    ASR spelling differs from the text (names, numbers), so only matching words are trusted.
    """
    words = text.split()
    if not words:
        return []
    known = [None] * len(words)
    heard = [w for w in spoken if _token(w.get("word", ""))]
    matcher = SequenceMatcher(None, [_token(w) for w in words], [_token(w["word"]) for w in heard], autojunk=False)
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            if _token(words[block.a + offset]):
                item = heard[block.b + offset]
                known[block.a + offset] = (min(item["start"], duration), min(item["end"], duration))
    result, index, clock = [], 0, 0.0
    while index < len(words):
        if known[index]:
            start, end = known[index]
            start = max(clock, start)
            clock = max(start, end)
            result.append([words[index], round(start, 3), round(clock, 3)])
            index += 1
            continue
        stop = index
        while stop < len(words) and known[stop] is None:
            stop += 1
        limit = max(clock, known[stop][0] if stop < len(words) else duration)
        sizes = [len(w) + 1 for w in words[index:stop]]
        begin, span, done = clock, limit - clock, 0
        for word, size in zip(words[index:stop], sizes, strict=True):
            start = begin + span * done / sum(sizes)
            done += size
            clock = begin + span * done / sum(sizes)
            result.append([word, round(start, 3), round(clock, 3)])
        index = stop
    return result


def cues(paths, number, report):
    asr_path = paths.path(f"reports/qc-asr.ch{number:03d}.json")
    asr = json.loads(asr_path.read_text()).get("chunks", {}) if asr_path.is_file() else {}
    qc_path = paths.path(f"reports/ch{number:03d}_qc.json")
    qc = json.loads(qc_path.read_text()) if qc_path.is_file() else {}
    flagged = {r["chunk_id"]: r for r in qc.get("flagged_chunks", [])}
    manifest_path = paths.path(f"tts/ch{number:03d}/manifest.json")
    manifest = json.loads(manifest_path.read_text())["audio"] if manifest_path.is_file() else []
    speeds = tempo.effective_overrides(paths, number, manifest)
    result = []
    for cue in report.get("timestamps", []):
        duration = cue["end_s"] - cue["start_s"]
        flag = flagged.get(cue["chunk_id"])
        heard = asr.get(cue["chunk_id"], {})
        # ASR belongs to one render; a different length means it describes another one.
        usable = heard.get("words", []) if abs(heard.get("duration", 0) - duration) < .25 else []
        result.append({"id": cue["chunk_id"], "segment": (cue["segment_ids"] or [None])[0],
                       "start": round(cue["start_s"], 3), "end": round(cue["end_s"], 3),
                       "words": align_words(cue["display_text"], usable, duration),
                       "tempo": speeds.get(cue["chunk_id"], 1), "rendered": cue.get("tempo", 1),
                       "flags": flag["flags"] if flag else [],
                       "heard": heard.get("text", "") if flag else ""})
    return result, {"cer": qc.get("overall_masked_cer"), "flagged": qc.get("flagged_count"),
                    "status": qc.get("status")}


def render_outdated(report, timeline, settings):
    """True when the exported file no longer matches the current speed, pauses, loudness or subtitles."""
    from dataclasses import asdict
    rhythm = settings.tts.rhythm
    old = (report.get("m4b_normalization") or {}).get("requested_lufs")
    return (report["assembly"]["policy"] != asdict(rhythm.dsp())
            or old is not None and abs(old - rhythm.target_lufs) > 1e-6
            or report.get("subtitle_max_chars", 0) != settings.audio.subtitle_max_chars
            or any(abs(tempo.combined(rhythm.tempo, c["tempo"]) - c["rendered"]) > .005 for c in timeline))


def chapter(work, book_id, number, settings):
    record = next((b for b in rows(work / "library.db", "SELECT * FROM books WHERE book_id=?",
                                   (validate_id(book_id),))), None)
    if record is None:
        raise ValueError(f"Unknown book: {book_id}")
    paths = BookPaths(work, book_id)
    data, jobs, head = _chapter(paths, number), _jobs(paths), _heads(paths).get(number)
    unit = f"ch{number:03d}"
    checked = _result(paths, jobs, unit, "p6_checks") or {}
    candidate = checked.get("output") if isinstance(checked.get("output"), dict) else {}
    issues = {}
    for flag in (checked.get("final_checks") or {}).get("flags", []):
        issues.setdefault(flag["id"], []).append({k: flag.get(k) for k in ("kind", "severity", "detail", "message")
                                                 if flag.get(k)})
    analysis = _result(paths, jobs, unit, "p2_analysis") or {}
    names = labels(work, record["series_id"])
    hints = {r["id"]: r for r in analysis.get("segments", [])}
    report = _report(paths, number)
    audio = paths.path(f"out/{unit}.m4b")
    timeline, quality = cues(paths, number, report) if report and audio.is_file() else ([], None)
    approval = (jobs.get((unit, "approval")) or {}).get("status")
    drafts = {s.id: formatting.markdown(candidate[s.id]).strip() for s in data.segments if s.id in candidate}
    source = _source(paths, number, head["revision"]) if head else {}
    # Hand edits also differ from the translation, but they came after it: nothing new to adopt.
    adopted = source.get("base_source", source).get("candidate_sha256") == data_hash(drafts)

    def open_issues(s):
        # The checks read the new translation; once that sentence is edited they no longer describe it.
        return issues.get(s.id, []) if not s.text_vi or s.text_vi.strip() == drafts.get(s.id) else []
    return {
        "book": book_id, "number": number, "title": data.title_en, "revision": head["revision"] if head else None,
        "approved": bool(head and head["approved"] == head["revision"] and approval == "DONE"),
        "approval_status": approval, "has_candidate": bool(candidate),
        "new_candidate": bool(candidate) and not adopted and any(
            drafts.get(s.id) and drafts[s.id] != s.text_vi.strip() for s in data.segments),
        "origin": source.get("kind"),
        "segments": [{"id": s.id, "kind": s.kind, "en": s.text_en, "vi": s.text_vi,
                      "candidate": drafts.get(s.id, ""),
                      "speech": _speech(hints[s.id], names) if s.id in hints else [],
                      "issues": open_issues(s)} for s in data.segments],
        "audio": {"duration_s": report["assembly"]["duration_s"], "cues": timeline, "qc": quality,
                  "version": str(audio.stat().st_mtime_ns),
                  "current": bool(head and report.get("revision") == head["revision"]),
                  "tempo": settings.tts.rhythm.tempo,
                  "stale": (jobs.get((unit, "export")) or {}).get("status") != "DONE"
                  or render_outdated(report, timeline, settings)}
        if timeline else None}


@lru_cache(maxsize=16)
def _yaml(path, stamp):
    import yaml
    return yaml.load(Path(path).read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or []


def _entries(path):
    return _yaml(str(path), path.stat().st_mtime_ns) if path.is_file() else []


def story_terms(series, book_id, glossary, limit=40):
    """Terms the translation uses, those with more than one rendering first; decided ones left out."""
    chapters = sorted((series / "story" / book_id).glob("ch*.json"))
    terms = json.loads(chapters[-1].read_text())["terms"].values() if chapters else []
    settled = {s.casefold() for g in glossary for s in g["source"]}
    result = []
    for term in terms:
        used = sorted(([v, n] for v, n in term["vi"].items() if n), key=lambda x: -x[1])
        if term["en"].casefold() not in settled and sum(n for _, n in used) > 1:
            result.append({"en": term["en"], "renderings": used})

    def consistent(term):  # "các avatar" is not another way to say "avatar".
        main = term["renderings"][0][0].casefold()
        return all(main in v.casefold() or v.casefold() in main for v, _ in term["renderings"])
    return sorted(result, key=lambda t: (consistent(t), -sum(n for _, n in t["renderings"])))[:limit]


def telling(samples, limit=3):
    """First, middle and last line that really contain a form of address."""
    from lnab.translation.checks import OTHER, SELF
    words = SELF | OTHER - {"bạn"}
    shown = [s for s in samples if words & set(re.findall(r"\w+", s["vi"].casefold()))] or samples
    picks = {round(i * (len(shown) - 1) / max(1, limit - 1)) for i in range(limit)} if shown else ()
    return [shown[i] for i in sorted(picks)]


def people(work, book_id):
    """Characters, who talks to whom in this book, and terms: what a person decides before translating on."""
    from lnab.glossary import edit
    from lnab.translation.compact import grouped, lasting
    record = next((b for b in rows(work / "library.db", "SELECT * FROM books WHERE book_id=?",
                                   (validate_id(book_id),))), None)
    if record is None:
        raise ValueError(f"Unknown book: {book_id}")
    series = work / "series" / (record["series_id"] or "-")
    cards = [c for c in _entries(series / "characters.yaml") if not c.get("same_as")]
    known = {c["id"] for c in cards}
    paths = BookPaths(work, book_id)
    jobs, talk, spoken = _jobs(paths), {}, {}
    for unit in sorted(p.stem for p in paths.path("segments").glob("ch*.json")):
        analysis = _result(paths, jobs, unit, "p2_analysis")
        if not analysis:
            continue
        output = (_result(paths, jobs, unit, "p6_checks") or {}).get("output")
        for hint in analysis["segments"]:
            for qid, quote in hint.get("quote_attribution", {}).items():
                a, b = quote.get("speaker"), quote.get("addressee")
                if quote.get("type") != "speech" or a not in known:
                    continue
                spoken[a] = spoken.get(a, 0) + 1
                if b not in known or a == b:
                    continue
                pair = talk.setdefault((a, b), {"lines": 0, "samples": []})
                pair["lines"] += 1
                text = isinstance(output, dict) and formatting.region(output.get(hint["id"], ""), {"tag": "q", "id": qid})
                if text and len(formatting.plain(text)) > 12:
                    pair["samples"].append({"id": hint["id"], "vi": formatting.plain(text).strip()[:200]})
    decided = {}
    for item in _entries(series / "address.yaml"):
        if item.get("status") != "rejected" and {item["from_id"], item["to_id"]} <= known:
            decided.setdefault((item["from_id"], item["to_id"]), []).append({
                "id": item["id"], "self_term": item["self_term"], "other_term": item["other_term"],
                "status": item.get("status", "proposed"), "condition": item.get("knowledge_condition", "any"),
                "persona": item.get("persona_id") or None})
    pairs = []
    for key in {**talk, **decided}:
        seen, address = talk.get(key, {"lines": 0, "samples": []}), decided.get(key, [])
        address = [a for a in address if a["status"] == "approved"] or list(
            {(a["self_term"], a["other_term"], a["condition"], a["persona"]): a for a in reversed(address)}.values())[::-1]
        pairs.append({"from": key[0], "to": key[1], "lines": seen["lines"],
                      "samples": telling(seen["samples"]), "address": address,
                      "ask": seen["lines"] >= ASK_FROM_LINES and all(a["status"] != "approved" for a in address)})
    pairs.sort(key=lambda p: (any(a["status"] == "approved" for a in p["address"]), -p["lines"]))

    def person(card):
        facts = [f for f in card.get("facts", []) if f.get("status") != "rejected"]
        def approved(field):
            return next((f["value"] for f in facts if f["field"] == field and f.get("status") == "approved"), "")
        label = card["label"]
        aliases = dict.fromkeys(f["value"] for f in facts if f["field"] in {"name", "alias"} and f["value"] != label)
        roles = grouped(lasting([{"status": "proposed", **f} for f in facts if f["field"] == "role"])).get("role", [])
        return {"id": card["id"], "label": label, "status": card.get("status", "proposed"),
                "kind": card.get("entity_kind", "person"), "lines": spoken.get(card["id"], 0),
                "aliases": list(aliases)[:8], "roles": roles[:4], "narration": approved("narration_default"),
                "inner_self": approved("inner_self")}
    order = {"approved": 0, "proposed": 1, "rejected": 2}
    characters = sorted(map(person, cards), key=lambda c: (order[c["status"]], -c["lines"], c["label"]))
    glossary = edit.glossary(series)
    return {"series": record["series_id"], "volume": record["volume"], "analyzed": bool(talk or spoken),
            "characters": characters, "pairs": pairs, "glossary": glossary,
            "terms": story_terms(series, book_id, glossary)}


def run_report(work, run_id):
    folder = work / "runs" / validate_id(run_id)
    job = json.loads((folder / "job.json").read_text())
    report = tracing.timings(work, run_id=run_id, book=job["book"])
    ledger_path = work / "model-costs" / f"{run_id}.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.is_file() else {}
    pause = folder / "pause"
    failures = tracing.read_events(folder / "failures.jsonl")
    stages = report["stages"]
    return {"id": run_id, "book": job["book"], "job": job["id"], "status": report["status"],
            "segments_done": report["segments_done"], "segments_total": report["segments_total"],
            "chapters_done": report["completed_chapters"], "eta": report["eta_local"],
            "started": report["start_time_local"], "seconds_per_segment": report["seconds_per_segment"],
            "active": [{k: s.get(k) for k in ("stage", "chapter")} for s in report["active_stages"]][-1:],
            "stages": {k: {f: v[f] for f in ("wall_s", "calls", "failures", "prompt_tokens", "completion_tokens",
                                              "settled_usd")} for k, v in stages.items()},
            "spent_usd": sum(v["settled_usd"] for v in stages.values()),
            "reserved_usd": sum(v["reserved_usd"] for v in stages.values()),
            "cap_usd": float(ledger["cap"]) if ledger.get("cap") else None,
            "pausing": pause.is_file() and pause.read_text().strip() == "requested",
            "last_error": failures[-1]["message"] if failures and report["status"] == "failed" else None}


def runs(work, limit=5):
    markers = sorted((work / "runs").glob("*/job.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [run_report(work, p.parent.name) for p in markers[:limit]]


def active_units(work, book_id):
    """What the running job is doing now, with counts when the stage reports them."""
    paths = BookPaths(work, book_id)
    return [{"unit": u, "stage": s, "progress": json.loads(j["progress"] or "{}")}
            for (u, s), j in _jobs(paths).items() if j["status"] == "RUNNING"]


def estimate(spaces, work, book_id, numbers):
    """Cost and time from the latest finished API run anywhere in the library; None without one."""
    measured = [(p.stat().st_mtime, space, p.parent.name) for space in spaces.values()
                for p in (space / "runs").glob("*/job.json")]
    paths = BookPaths(work, book_id)
    counts = {n: len(_chapter(paths, n).segments) for n in numbers}
    segments = sum(counts.values())
    for _, space, run_id in sorted(measured, reverse=True):
        run = run_report(space, run_id)
        if not run["segments_done"] or not run["spent_usd"]:
            continue
        text = sum(v["settled_usd"] for k, v in run["stages"].items() if k not in WHOLE_BOOK_STAGES)
        whole = [v for k, v in run["stages"].items() if k in WHOLE_BOOK_STAGES]
        usd, seconds = text / run["segments_done"] * segments, run["seconds_per_segment"] * segments
        extracted = (_jobs(paths).get(("v2-e1", "e1_extract")) or {}).get("status") == "DONE"
        if not extracted and sum(v["settled_usd"] for v in whole):
            source = BookPaths(space, run["book"])
            size = sum(len(_chapter(source, int(p.stem[2:])).segments)
                       for p in source.path("segments").glob("ch*.json"))
            mine = sum(len(_chapter(paths, int(p.stem[2:])).segments) for p in paths.path("segments").glob("ch*.json"))
            usd += sum(v["settled_usd"] for v in whole) * mine / size
            seconds += sum(v["wall_s"] for v in whole) * mine / size
        return {"segments": segments, "usd": round(usd, 2), "seconds": round(seconds), "from_run": run_id,
                "includes_extraction": not extracted}
    return {"segments": segments, "usd": None, "seconds": None, "from_run": None, "includes_extraction": None}
