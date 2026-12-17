# T1b — preset-voice audition with T1 B-small phrasing

Private isolated test under `work/t1b/`; no production S7/S8/S9 path, no approvals.
Phrasing is fixed to the T1 B-small chunk texts (100 chunks, no new director/LLM calls).

## Voice support (generic code)

`src/lnab/services/voices.py` adds a per-request voice spec:
- legacy `narrator` clone keeps the exact old request payload and cache context
  `{"reference_hash": ...}` so existing clone audio identities stay valid;
- a preset name (string or `{"kind":"preset","name":...}`) resolves through the
  installed SDK (`list_preset_voices()` / aliases);
- a reference clip (`{"kind":"clone","reference":"local/path.wav"}`) is local-only.

The voice service accepts those fields on `/v1/audio/speech` and exposes
`GET /v1/voices` from the SDK metadata. Cache identity (`s8_tts.chunk_identity`)
uses `voices.cache_context`: legacy clone unchanged; preset adds `voice_spec`;
clone adds `voice_spec` + `voice_clip_hash`. Config gained an optional
`tts.voice_spec` (default `None`). Synthetic tests are in `tests/test_t1b.py`.

## Installed list vs model card

The installed SDK file has **25 preset voices**: North **15**, Central **2**,
South **8**; Natural 11, News 4, Storytelling 10. The model card says 23
(North 13, Central 2, South 8) → **+2 North** mismatch. The live `/v1/voices`
endpoint lists 26 because the service also enrolls the consented `narrator`
clone at startup (not a preset). Default preset is **Hải Đăng**; aliases
include Minh Quân/Minh Quân Pro → Hải Đăng.

## Renders

- Short excerpt (all 25 presets): T1 B-small chunks 76–89 (sample indices 75–88,
  14 chunks) containing narration, dialogue with attribution, italic inner
  monologue, English terms and the stutter `Th-thế giới`. Fixed excerpt text;
  voice speed makes actual duration **37.7–57.2 s**.
  Files: `work/t1b/short/<NN>_<region>_<gender>_<style>_<voice>.mp3`.
- Full sample (10 Storytelling presets + default Minh Quân alias): same 100
  B-small chunks; files `work/t1b/full/<voice>.mp3` (`Minh_Quân.mp3` for the
  alias, canonical Hải Đăng).
- Fixed seed 42, temperature 0.8, 350 ms pauses, loudnorm -16/TP -1.5/LRA 11/128k,
  same normalization and ASR (faster-whisper small) as T1.

36 files rendered (25 short + 11 full), **0 chunk failures, 0 clipping, 0 silent**.
Synthesis wall time 113 s short + 394 s full. Index, QC table and CER:
`work/t1b/voices.md`; metadata `work/t1b/render_asr.json`; installed list
`work/t1b/voices-installed.json`. No files pushed (all under ignored `work/`).
