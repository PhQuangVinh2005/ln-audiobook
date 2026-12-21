"""Synthetic-only T3 production bridge, rhythm, export and ASR QC contracts."""
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from lnab.audio import qc as qc_module
import shutil
import sys
from lnab.audio.export import build_cues, build_ffmetadata, build_srt, build_vtt, encode_m4b, probe_media
from lnab.audio.rhythm import assemble, gap_ms, write_pcm
from lnab.audio.qc import masked_terms, qc_best_effort, summarize_qc
from lnab.bridge import bridge_chapter, verify_bridge_source
from lnab.cache import BlockedWork, StaleWork
from lnab.config import RhythmSettings, load_config
from lnab.models import ChapterRecord, Segment, StageResult
from lnab.revisions import approve, import_edits, require_approval, review_status, save_revision
from lnab.runner import StageContext
from lnab.services.tts_adapters import AdapterResult, require_engine
from lnab.speech import clean_display_text, speech_chunks, split_sentences
from lnab.stages.s7_speech_prep import prepare_chapter
from lnab.stages.s8_tts import chunk_identity, refresh_audio_identity, synthesize_chapter
from lnab.stages.s9_export import export_book, export_chapter
from lnab.storage import BookPaths, file_hash
from lnab.state import StateStore

ROOT = Path(__file__).resolve().parents[1]


def make_ctx(tmp_path, *, local=False):
    settings, _ = load_config(ROOT / "config/default.yaml", use_local=local)
    paths = BookPaths(tmp_path / "work", "synthetic")
    paths.initialize()
    ctx = StageContext(settings, paths, StateStore(paths), paths.path("source/book.epub"),
                       "synthetic-source", "Synthetic Book")
    ctx.root = ROOT
    return ctx


def fake_f5_config(settings, tmp_path):
    assets = tmp_path / "f5-assets"
    assets.mkdir(exist_ok=True)
    for name in ("checkpoint.pt", "vocab.txt", "arch.yaml"):
        (assets / name).write_bytes(b"synthetic-" + name.encode())
    reference = assets / "reference.wav"
    write_pcm(reference, 24000, np.concatenate([
        np.zeros(600), .2 * np.sin(np.arange(24000) * .1), np.zeros(600)]))
    settings.tts.engine = "f5"
    settings.tts.voice = "f5_author_demo"
    settings.tts.default_name_mode = "A"
    settings.audition = {
        "f5_profiles": {"f5_author_demo_A": {
            "engine": "f5", "voice": "author_demo", "name_mode": "A",
            "reference": {"path": str(reference), "text": "Xin chào.",
                          "provenance": "author-demo"}}},
        "f5_settings": {
            "checkpoint": str(assets / "checkpoint.pt"), "vocab": str(assets / "vocab.txt"),
            "architecture": str(assets / "arch.yaml"), "vocoder": str(assets),
            "sdk_version": "1.0.1", "references": {}, "cache": str(assets / "cache"),
            "nfe": 32, "cfg": 2.0, "speed": 1.0, "sway": -1.0, "target_rms": .1},
    }
    return assets / "reference.wav"


def make_chapter(ctx, *, number=1, approved=True, text_vi="Aoi mở cánh cửa gỗ nhỏ trong khu vườn yên tĩnh. Cậu bé bước chậm qua hành lang dài và nhìn những khung cửa sổ gỗ cũ kỹ."):
    chapter = ChapterRecord(chapter=number, title_en=f"Chapter {number}", segments=[
        Segment(id=f"c{number:03d}-s0001", kind="narration", text_en="Aoi opened the gate. The boy walked slowly.",
                 text_vi=text_vi)])
    save_revision(ctx, chapter, "synthetic_translation")
    unit = f"ch{number:03d}"
    ctx.state.start(unit, "translate", "synthetic-id", "synthetic-id")
    ctx.state.finish(unit, "translate", StageResult(outputs={}, counts={"segments": 1}))
    if approved:
        approve(ctx, number)
    return chapter


def float_tone(seconds=.8, rate=24000, frequency=220):
    t = np.arange(round(seconds * rate)) / rate
    return (0.15 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


class FakeAdapter:
    def __init__(self, *, fail_first=False):
        self.calls = []
        self.fail_first = fail_first

    def synthesize(self, text, *, seed=42):
        self.calls.append((text, seed))
        if self.fail_first and len(self.calls) == 1:
            raise ValueError("empty synthetic")
        seconds = max(.8, len(text) / 20.0)
        stream = BytesIO()
        wavfile.write(stream, 24000, float_tone(seconds))
        return AdapterResult(stream.getvalue(), {
            "duration_seconds": seconds, "inference_seconds": .1, "raw_peak": .15,
            "rms_dbfs": -25.0, "torch_peak_allocated_mib": 1.0, "torch_peak_reserved_mib": 2.0})


def fake_qc_runner(command, env, input_path, output_path):
    request = json.loads(Path(input_path).read_text())
    chunks = {}
    for chunk in request["chunks"]:
        tokens = chunk["display_text"].split()
        words = [{"word": token, "start": i * .1, "end": i * .1 + .08}
                 for i, token in enumerate(tokens)]
        chunks[chunk["id"]] = {"text": chunk["display_text"], "words": words,
                               "duration": chunk["seconds"], "language_probability": .99}
    Path(output_path).write_text(json.dumps({"status": "ok", "chunks": chunks}, ensure_ascii=False))


def test_four_tier_rhythm_alias_and_sample_accurate_assembly(tmp_path):
    base = RhythmSettings()
    assert (base.clause_gap_ms, base.sentence_gap_ms, base.paragraph_gap_ms,
            base.scene_break_gap_ms, base.min_chunk_chars, base.max_chunk_chars) == (180, 320, 550, 1200, 40, 220)
    alias = RhythmSettings.model_validate({"intra_paragraph_gap_ms": 200})
    assert alias.sentence_gap_ms == 200 and base.dsp().sentence_gap_ms == 320
    assert base.overridden({"intra_paragraph_gap_ms": 250}).sentence_gap_ms == 250
    local = tmp_path / "local.yaml"
    local.write_text("tts:\n  rhythm:\n    intra_paragraph_gap_ms: 260\n")
    selected, _ = load_config(ROOT / "config/default.yaml", local_path=local)
    assert selected.tts.rhythm.sentence_gap_ms == 260
    with pytest.raises(ValueError):
        RhythmSettings.model_validate({"intra_paragraph_gap_ms": 200, "sentence_gap_ms": 201})
    with pytest.raises(ValueError):
        base.overridden({"min_chunk_chars": 300, "max_chunk_chars": 220})
    with pytest.raises(ValueError):
        base.overridden({"unknown": 1})
    changed = base.overridden({"sentence_gap_ms": 345, "paragraph_gap_ms": 600})
    assert changed.sentence_gap_ms == 345 and base.sentence_gap_ms == 320
    paths = []
    for i in range(5):
        path = tmp_path / f"tone{i}.wav"
        write_pcm(path, 24000, .2 * np.sin(np.arange(24000) * .05))
        paths.append(path)
    rows = [
        {"path": str(paths[0]), "id": "a", "gap_kind": "clause"},
        {"path": str(paths[1]), "id": "b", "gap_kind": "sentence"},
        {"path": str(paths[2]), "id": "c", "gap_kind": "paragraph"},
        {"path": str(paths[3]), "id": "d", "gap_kind": "scene_break"},
        {"path": str(paths[4]), "id": "e", "gap_kind": "paragraph"},
    ]
    target = tmp_path / "assembled.wav"
    result = assemble(rows, target, base.dsp())
    expected = 5 + (180 + 320 + 550 + 1200) / 1000
    assert result["duration_s"] == pytest.approx(expected, abs=.001)
    assert [r["gap_ms"] for r in result["chunks"]] == [180, 320, 550, 1200, 0]
    assert result["chunks"][0]["start_sample"] == 0
    assert result["chunks"][1]["start_sample"] == result["chunks"][0]["end_sample"] + round(24000 * .18)
    assert result["chunks"][-1]["end_sample"] == round(expected * 24000)
    assert gap_ms({}, base.dsp()) == 320
    assert gap_ms({"paragraph_end": True}, base.dsp()) == 550
    assert gap_ms({"scene_end": True}, base.dsp()) == 1200


def test_sentence_first_chunking_display_tts_short_guard_and_clause_split(tmp_path):
    settings, _ = load_config(ROOT / "config/default.yaml", use_local=False)
    settings.tts.engine = "f5"
    settings.tts.rhythm = settings.tts.rhythm.overridden({
        "min_chunk_chars": 40, "max_chunk_chars": 90})
    chapter = ChapterRecord(chapter=1, title_en="Chapter 1", segments=[
        Segment(id="c001-s0001", text_en="x",
                text_vi="<!-- c001-s0001 --> **Aoi** đọc 2 km. Hả? * * Cậu bé quay đầu nhìn về phía cánh cửa gỗ lớn trong khu vườn yên tĩnh."),
        Segment(id="c001-s0002", text_en="x", text_vi="Hả?"),
        Segment(id="c001-s0003", text_en="x",
                text_vi="Trời hôm nay rất đẹp; gió nhẹ thổi qua hàng cây trong vườn, ánh nắng chiếu xuống con đường nhỏ trước nhà và lũ trẻ chạy đùa vui vẻ bên bờ sông."),
        Segment(id="c001-s0004", kind="scene_break", text_en="", text_vi=""),
    ])
    manifest = speech_chunks(chapter, settings, [])
    chunks = manifest["chunks"]
    assert manifest["schema_version"] == 2
    assert chunks[0]["display_text"].startswith("Aoi đọc 2 km. Hả?")
    assert "<!--" not in chunks[0]["display_text"] and "*" not in chunks[0]["display_text"]
    assert chunks[0]["tts_text"] == "aoi đọc hai ki lô mét. hả?"
    assert "cậu bé quay đầu" not in chunks[0]["tts_text"]
    assert chunks[0]["segment_ids"] == ["c001-s0001"]
    # Short first sentence in segment 2 must not merge across the paragraph boundary.
    assert any(c["segment_ids"] == ["c001-s0002"] and c["display_text"] == "Hả?" for c in chunks)
    # Long sentence is split only at clause punctuation and tagged clause.
    long_chunks = [c for c in chunks if c["segment_ids"] == ["c001-s0003"]]
    assert len(long_chunks) >= 2
    assert all(len(c["display_text"]) <= 90 and len(c["tts_text"]) <= 90 for c in long_chunks[:-1])
    assert any(c["gap_kind"] == "clause" for c in long_chunks[:-1])
    assert chunks[-1]["gap_kind"] == "scene_break"
    assert all(c["id"] and c["segment_ids"] and c["gap_kind"] for c in chunks)
    assert clean_display_text("**Aoi** * * đọc *2 km*.") == "Aoi đọc 2 km."
    assert split_sentences("Aoi đi. “Hả?” Bạn ấy về!") == ["Aoi đi.", "“Hả?”", "Bạn ấy về!"]
    assert chunks[0]["tts_text"] != chunks[0]["tts_text"].upper()


def test_bridge_non_destructive_revision_and_explicit_approval(tmp_path):
    ctx = make_ctx(tmp_path)
    chapter = ChapterRecord(chapter=1, title_en="Chapter 1", segments=[
        Segment(id="c001-s0001", text_en="Aoi waved.", text_vi=""),
        Segment(id="c001-s0002", text_en="The gate was open.", text_vi="")])
    save_revision(ctx, chapter, "synthetic_initial")
    ctx.state.start("ch001", "translate", "old", "old")
    ctx.state.fail("ch001", "translate", "StaleWork: synthetic stale")
    key = "candidate-key"
    candidate = {"c001-s0001": "Aoi **vẫy tay**.", "c001-s0002": "Cánh cổng đã **mở**."}
    writer = ctx.writer("p6_checks", "ch001")
    rel = f"analysis/v2/p6_checks/ch001/{key}/result.json"
    writer.write_json(rel, {"output": candidate, "candidate_format": 2})
    ctx.state.start("ch001", "p6_checks", key, key)
    ctx.state.finish("ch001", "p6_checks",
                     StageResult(outputs={rel: file_hash(ctx.paths.path(rel))}, counts={"segments": 2}))
    result = bridge_chapter(ctx, 1)
    assert result["changed"] and result["approved"] is False
    assert ctx.state.head(1)["revision"] == result["revision"]
    assert ctx.state.head(1)["approved"] is None
    assert review_status(ctx, 1)["translation_source"]["kind"] == "v3.4_candidate"
    with pytest.raises(BlockedWork, match="approval"):
        require_approval(ctx, 1)
    approved = approve(ctx, 1)
    assert approved["approved"] is True
    assert require_approval(ctx, 1) == result["revision"]
    # Source candidate change is detected and never auto-rerun.
    ctx.paths.path(rel).write_text(json.dumps({"output": candidate | {"c001-s0001": "Aoi chạy."},
                                                "candidate_format": 2}))
    with pytest.raises(StaleWork, match="bridge source"):
        verify_bridge_source(ctx, 1)
    ctx.paths.path(rel).write_text(json.dumps({"output": candidate, "candidate_format": 2}) + "\n")
    ctx.state.record_artifact(rel, "ch001", "p6_checks", file_hash(ctx.paths.path(rel)))
    make_chapter(ctx, number=2)
    edit = ctx.paths.path("text/ch001.vi.md")
    edit.write_text(edit.read_text().replace("vẫy tay", "gật đầu"))
    manual = import_edits(ctx, 1)
    assert review_status(ctx, 1)["translation_source"]["base_revision"] == result["revision"]
    with pytest.raises(BlockedWork):
        require_approval(ctx, 1)
    assert approve(ctx, 1)["stale_chapters"] == [2]
    assert require_approval(ctx, 1) == manual["revision"]
    with pytest.raises(BlockedWork):
        require_approval(ctx, 2)


def test_hard_gates_stale_null_voice_and_cache_reuse(tmp_path, monkeypatch):
    ctx = make_ctx(tmp_path)
    fake_f5_config(ctx.settings, tmp_path)
    make_chapter(ctx, approved=False)
    with pytest.raises(BlockedWork):
        prepare_chapter(ctx, 1, explicit=True)
    with pytest.raises(BlockedWork):
        synthesize_chapter(ctx, 1, explicit=True, adapter=FakeAdapter())
    with pytest.raises(BlockedWork):
        export_chapter(ctx, 1, explicit=True)
    approve(ctx, 1)
    manifest = prepare_chapter(ctx, 1, explicit=True)
    assert manifest.counts["chunks"] >= 2
    adapter = FakeAdapter()
    first = synthesize_chapter(ctx, 1, explicit=True, adapter=adapter)
    first_calls = len(adapter.calls)
    assert first["cache_misses"] >= 2
    assert first_calls == first["cache_misses"] and first["cache_hits"] == 0
    second = synthesize_chapter(ctx, 1, adapter=adapter)
    assert second["calls_this_run"] == 0 and len(adapter.calls) == first_calls
    # Rhythm-only changes do not change semantic chunk identities.
    base_key = chunk_identity(ctx, {"tts_text": "Xin chào."})
    ctx.settings.tts.rhythm = ctx.settings.tts.rhythm.overridden({"sentence_gap_ms": 500})
    assert chunk_identity(ctx, {"tts_text": "Xin chào."}).key == base_key.key
    refresh_audio_identity(ctx, 1)
    assert ctx.state.job("ch001", "tts")["status"] == "DONE"
    # Seed/voice/reference changes do change the key.
    ctx.settings.tts.seed = 43
    assert chunk_identity(ctx, {"tts_text": "Xin chào."}).key != base_key.key
    ctx.settings.tts.seed = 42
    with pytest.raises(ValueError, match="explicit preset"):
        ctx.settings.tts.voice = None
        synthesize_chapter(ctx, 1, explicit=True, adapter=FakeAdapter())
    with pytest.raises(ValueError, match="retired"):
        require_engine(__import__("types").SimpleNamespace(engine="vieneu"))
    assert load_config(ROOT / "config/default.yaml", use_local=False)[0].tts.voice is None


def test_export_m4b_chapters_subtitles_and_cache_reuse(tmp_path, monkeypatch):
    ctx = make_ctx(tmp_path)
    assets = fake_f5_config(ctx.settings, tmp_path)
    make_chapter(ctx, approved=True)
    prepare_chapter(ctx, 1, explicit=True)
    adapter = FakeAdapter()
    synth = synthesize_chapter(ctx, 1, explicit=True, adapter=adapter)
    assert synth["cache_misses"] >= 2
    monkeypatch.setattr(qc_module, "_conda_env_python", lambda *_: Path(__import__("sys").executable))
    monkeypatch.setattr(qc_module, "_asr_model_path", lambda *_: assets)
    exported = export_chapter(ctx, 1, explicit=True, qc_runner=fake_qc_runner)
    assert Path(exported["m4b"]).is_file() and Path(exported["srt"]).is_file()
    probe = exported["probe"]
    assert probe["audio"]["codec"] == "aac" and probe["audio"]["profile"] == "LC"
    assert probe["audio"]["sample_rate"] == "48000" and probe["audio"]["channels"] == 1
    assert probe["subtitle"]["codec"] == "mov_text" and probe["subtitle"]["language"] == "vie"
    assert len(probe["chapters"]) == 1 and probe["chapters"][0]["title"] == "Chapter 1"
    srt = Path(exported["srt"]).read_text()
    vtt = Path(exported["vtt"]).read_text()
    assert "Aoi mở cánh cửa" in srt and "**" not in srt and "<!--" not in srt
    assert vtt.startswith("WEBVTT") and "00:00:00.000" in vtt
    assert Path(exported["qc"]["json"]).is_file() and Path(exported["qc"]["markdown"]).is_file()
    # Rhythm change re-exports without synthesizing any chunk again.
    before_calls = len(adapter.calls)
    ctx.settings.tts.rhythm = ctx.settings.tts.rhythm.overridden({"sentence_gap_ms": 420})
    with pytest.raises(StaleWork):
        export_chapter(ctx, 1)
    reexported = export_chapter(ctx, 1, explicit=True, qc_runner=fake_qc_runner)
    assert len(adapter.calls) == before_calls
    assert reexported["timestamps"][0]["gap_ms"] == 420
    assert ctx.state.job("ch001", "tts")["status"] == "DONE"


def test_multichapter_export_gates_every_chapter_and_returns_cached_paths(tmp_path, monkeypatch):
    ctx = make_ctx(tmp_path)
    assets = fake_f5_config(ctx.settings, tmp_path)
    make_chapter(ctx)
    make_chapter(ctx, number=2, approved=False)
    with pytest.raises(BlockedWork, match="approval"):
        export_book(ctx, [1, 2])
    assert not ctx.paths.path("out/book.m4b").exists()
    approve(ctx, 2)
    adapter = FakeAdapter()
    for number in (1, 2):
        prepare_chapter(ctx, number)
        report = synthesize_chapter(ctx, number, adapter=adapter)
        if number == 2:
            assert report["cache_misses"] == 0  # identical speech, different chapter/chunk IDs
    monkeypatch.setattr(qc_module, "_conda_env_python", lambda *_: Path(sys.executable))
    monkeypatch.setattr(qc_module, "_asr_model_path", lambda *_: assets)
    report = export_book(ctx, [1, 2], qc_runner=fake_qc_runner)
    left, right = report["chapter_bounds"]
    assert left["end_sample"] == right["start_sample"]
    assert [c["title"] for c in report["probe"]["chapters"]] == ["Chapter 1", "Chapter 2"]
    assert all(report["qc"][n]["status"] == "ok" for n in (1, 2))
    cached = export_book(ctx, [1, 2])
    assert cached["cached"] and cached["m4b"] == report["m4b"]


def test_m4b_ffmetadata_subtitles_synthetic_multichapter(tmp_path):
    rows = []
    for i in range(2):
        p = tmp_path / f"part{i}.wav"
        write_pcm(p, 24000, float_tone(1.0))
        rows.append({"path": str(p), "id": f"c001-s000{i+1}-p001", "gap_kind": "sentence",
                     "display_text": f"Câu {i+1}.", "segment_ids": [f"c001-s000{i+1}"]})
    rhythm = RhythmSettings().overridden({"sentence_gap_ms": 320})
    assembly = assemble(rows, tmp_path / "book.wav", rhythm.dsp())
    cues = build_cues(rows, assembly["chunks"])
    assert cues[1]["start_s"] == pytest.approx(1.32, abs=.001)
    chapters = [{"start_s": 0.0, "end_s": assembly["duration_s"], "title": "Chapter 1"}]
    ffmpeg = shutil.which("ffmpeg") or str(Path(sys.executable).parent / "ffmpeg")
    ffprobe = shutil.which("ffprobe") or str(Path(sys.executable).parent / "ffprobe")
    encoding = encode_m4b(ffmpeg,
                          tmp_path / "book.wav", tmp_path / "book.m4b", rhythm=rhythm,
                          cues=cues, chapters=chapters, title="Synthetic Book",
                          scratch=tmp_path / "build")
    assert encoding["chapters"] == 1
    probe = probe_media(ffprobe, tmp_path / "book.m4b")
    assert probe["audio"]["codec"] == "aac" and probe["subtitle"]["language"] == "vie"
    assert probe["chapters"][0]["title"] == "Chapter 1"
    assert "START=0" in build_ffmetadata("Book", chapters)
    assert "WEBVTT" in build_vtt(cues) and "-->" in build_srt(cues)


def test_asr_qc_masking_flags_and_non_crashing_wrapper(tmp_path, monkeypatch):
    display = "Aoi đọc 2 km. Bạn ấy về nhà."
    assert "aoi" in masked_terms(display) and "aoi" in masked_terms(display)
    qc_input = {"book_id": "synthetic", "chapter": 1, "output_m4b": "/synthetic.m4b",
                "duration_s": 2.0, "metrics": {"mean_pause_ms": 300, "pause_share_pct": 10,
                                               "syllable_rate_proxy": 4.0},
                "rtf": .2, "inference_seconds": .4, "chunks": [
        {"id": "c1", "segment_ids": ["c001-s0001"], "display_text": display, "tts_text": display,
         "start_s": 0, "end_s": 1, "seconds": 1, "gap_ms": 320, "gap_kind": "sentence",
         "wav_path": str(tmp_path / "none.wav"), "rms_dbfs": -30},
        {"id": "c2", "segment_ids": ["c001-s0002"], "display_text": "Bạn ấy về nhà.",
         "tts_text": "Bạn ấy về nhà.", "start_s": 1.32, "end_s": 1.5, "seconds": .18,
         "gap_ms": 0, "gap_kind": "paragraph", "wav_path": str(tmp_path / "none.wav"),
         "rms_dbfs": -30}]}
    words = [{"word": token, "start": i * .1, "end": i * .1 + .05}
             for i, token in enumerate(display.split())]
    result = summarize_qc(qc_input, {"chunks": {
        "c1": {"text": display, "words": words, "duration": 1},
        "c2": {"text": "", "words": [], "duration": .18}}}, known_names=())
    assert result["chunks"] == 2 and result["flagged_count"] >= 1
    assert any(row["start_clock"] == "00:00:01.320" for row in result["flagged_chunks"])
    assert all(row["start_clock"].count(":") == 2 for row in result["chunk_results"])
    assert "truncated_or_silent" in result["flagged_chunks"][0]["flags"]
    # Worker/ASR exception becomes an unavailable QC receipt, never an export crash.
    ctx = make_ctx(tmp_path)
    unit = "ch001"
    writer = ctx.writer("export", unit)
    monkeypatch.setattr(qc_module, "_conda_env_python", lambda *_: Path(__import__("sys").executable))
    monkeypatch.setattr(qc_module, "_asr_model_path", lambda *_: tmp_path)
    summary = qc_best_effort(ctx, unit, qc_input, writer=writer,
                             worker_runner=lambda *a: (_ for _ in ()).throw(RuntimeError("synthetic ASR crash")))
    assert summary["status"] == "unavailable"
    assert ctx.paths.path("reports/ch001_qc.md").is_file()
    assert json.loads(ctx.paths.path("reports/ch001_qc.json").read_text())["status"] == "unavailable"


def test_cli_chapter_parser_accepts_c001():
    from lnab.cli import _chapter_argument
    assert _chapter_argument("c001", None) == 1
    assert _chapter_argument("1", None) == 1
    assert _chapter_argument(None, "c002") == 2
    with pytest.raises(ValueError):
        _chapter_argument("bad", None)
