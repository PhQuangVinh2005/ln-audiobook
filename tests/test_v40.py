"""Synthetic tests for V4.0 engine benchmark helpers and TTS phrasing utilities."""

import pytest

from lnab import engine_bench


def test_exact_prompt_hits_target_with_fake_tokenizer(monkeypatch):
    calls = {"n": 0}
    def fake_tokenize(base, model, text):
        calls["n"] += 1
        return len(text)//4
    monkeypatch.setattr(engine_bench, "tokenize", fake_tokenize)
    text, tokens = engine_bench.exact_prompt("http://x", "m", 100)
    assert 0 < tokens <= 100
    assert calls["n"] > 1


def test_compare_rows_pairs_by_requested_length():
    llama = {"single_stream": [{"target_tokens": 8192, "prompt_tokens": 8190,
                                "prefill_s": 2.0, "decode_tok_s": 20.0}]}
    vllm = {"single_stream": [{"target_tokens": 8192, "prompt_tokens": 8195,
                               "prefill_s": 1.0, "decode_tok_s": 30.0}]}
    rows = engine_bench.compare_rows(llama, vllm)
    assert rows[0]["target_tokens"] == 8192
    assert rows[0]["llama_decode_tok_s"] == 20.0 and rows[0]["vllm_decode_tok_s"] == 30.0


def test_benchmark_write_is_private_json(tmp_path):
    path = engine_bench.write(tmp_path/"bench.json", {"ok": True})
    assert path.read_text().strip().startswith("{")


def test_cleanup_unifies_quotes_removes_stray_emphasis_and_reports():
    from lnab import phrasing
    text, notes = phrasing.cleanup('Anh ấy nói: "Đi đi... *nhanh* lên"  và **dừng** lại')
    assert '“Đi đi… nhanh lên”' in text
    assert "**" not in text and "*" not in text
    assert {"quote_unify", "strip_emphasis", "ellipsis_unify"} <= set(notes)


def test_director_validation_only_allows_punctuation_changes():
    from lnab import phrasing
    before = "Cậu ấy chạy rất nhanh qua con phố đông người"
    assert phrasing.validate_director(before, "Cậu ấy chạy rất nhanh, qua con phố đông người.")
    with pytest.raises(ValueError, match="word sequence"):
        phrasing.validate_director(before, "Cậu ấy chạy nhanh qua con phố.")
    with pytest.raises(ValueError, match="markup"):
        phrasing.validate_director(before, before + " <break/>")


def test_breath_groups_preserve_words_and_respect_bounds():
    from lnab import phrasing
    text = ("Trời tối dần trên con phố nhỏ, gió thổi qua những tán cây. "
            "Cậu bé đứng đó, nhìn về phía xa, và nghĩ về ngày mai.")
    groups = phrasing.split_breaths(text)
    assert phrasing.words(" ".join(groups)) == phrasing.words(text)
    assert all(len(phrasing.words(group)) <= 30 for group in groups)


def test_sample_selection_is_deterministic_and_covers_features(tmp_path):
    from lnab import phrasing
    rows = []
    for index in range(1, 40):
        text = ("Trời tối dần trên con phố nhỏ " * 8) if index % 5 == 0 else (
            'Anh ta nói: "Đi đi... *nhanh* lên" và **dừng** lại' if index % 7 == 0
            else f"Đoạn văn số {index} có NEUROLINKER và vài từ tiếng Việt bình thường.")
        rows.append({"id": f"c001-s{index:04d}", "chapter": 1, "text": text})
    first = phrasing.select_sample(rows)
    second = phrasing.select_sample(rows)
    assert [s.id for s in first] == [s.id for s in second] and first


def test_director_edit_accepts_punctuation_and_falls_back_on_word_changes():
    from lnab import tts_eval
    text = "Cậu bé chạy qua con phố rồi trở về ngôi nhà"
    edited, stats = tts_eval.director_edit(text, lambda prompt: text.replace("phố", "phố,"))
    assert stats["accepted"] and "phố," in edited
    edited, stats = tts_eval.director_edit(text, lambda prompt: "Cậu bé chạy.")
    assert not stats["accepted"] and stats["fallbacks"] == 1 and edited == text


def test_variants_keep_words_and_breath_groups():
    from lnab import tts_eval
    text = ("Trời tối dần trên con phố nhỏ, gió thổi qua những tán cây. "
            "Cậu bé đứng đó, nhìn về phía xa, và nghĩ về ngày mai.")
    chunks, receipt = tts_eval.build_variant(text, "A")
    assert receipt["cleanup"] is not None and chunks
    group_chunks, _ = tts_eval.build_variant(text, "C")
    assert " ".join(group_chunks).split() == text.split()


def test_blind_packet_copies_audio_and_keeps_key_separate(tmp_path):
    from lnab import tts_eval
    audio = {}
    for name in ("A", "B"):
        path = tmp_path/f"{name}.mp3"
        path.write_bytes(b"fake")
        audio[name] = str(path)
    key = tts_eval.blind_packet(audio, tmp_path/"blind", "sample text")
    ratings = (tmp_path/"blind/ratings.md").read_text()
    assert "work/" not in ratings and "A.mp3" not in ratings and "B.mp3" not in ratings
    assert all(label in ratings for label in key["mapping"])
    assert all((tmp_path/"blind"/f"{label}.mp3").is_file() for label in key["mapping"])
    assert set(key["mapping"].values()) == set(audio.values())
