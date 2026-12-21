# T2b — persistent controls and isolated speech auditions

Production V3.2, approvals, S8 selection and existing outputs remain unchanged.
Single narrator is decided, not yet selected. F5 original Romaji **A** is chosen;
`f5_author_demo_A` is the leading baseline. VieNeu is retired/disabled, not
deleted. All five F5 profiles and four clean preset-generated reference WAVs
remain available without starting VieNeu.

## Persistent secrets and runtime overrides

The user's persistent-secret decision **supersedes env-only credential handling**.
Ignored `config/local.secrets.yaml`, **0600**:

```yaml
secrets:
  FPT_API_KEY: "replace-privately"
```

Run from the repository root:

```sh
conda run --no-capture-output -n lnab lnab secrets set FPT_API_KEY
conda run --no-capture-output -n lnab lnab secrets set HF_TOKEN
lnab secrets list
lnab secrets unset FPT_API_KEY
lnab config set tts.rhythm.paragraph_gap_ms 450
lnab config set registry.speech.fpt-tts-pro.default_voice fci_vietkhoa
```

Never paste keys into chat, tracked config, command arguments or logs. `set`
uses a hidden prompt or `--stdin` when piped; no `--value` argument.
Fresh lookup precedence: local store > environment > missing. No restart
required. Unsetting the local entry does not remove an environment fallback.
`list` exposes configured provider names, presence/source, masked hint only.
This is owner-readable plaintext, not OS-keychain encryption.

`SecretStore` accepts explicit path/environment injection for isolated tests.
Reject insecure permissions, symlinks and malformed YAML with redacted errors.
Writers lock, create a same-directory **0600** temporary before writing, fsync,
and atomically replace. Interrupted temporaries remain ignored/private.
No secret values/hashes enter render identities or cost ledgers.

Ignored `config/local.yaml` holds non-secret partial overrides and all five F5
profiles with paths/transcripts/provenance. Helpers preserve unrelated blocks,
validate before committing, and merge models by ID rather than reordering the
production registry. CLI/UI operations share `application.py`; credentials are
rejected in runtime overrides. Effective config reloads at the next render
boundary; in-flight renders keep their validated snapshot. Provider enablement
or key presence never substitutes for explicit cloud authorization.

## Rhythm and lifecycle

Typed `tts.rhythm`: trim **−45 dBFS**, pad **30 ms**, gaps **180/450/1200 ms**,
per-chunk sample-peak attenuation **−1.5 dBFS**, two-pass **−16 LUFS / LRA 11 /
−1.5 dBTP**, final **48 kHz mono / 128k MP3**. `peak_limit_dbtp` controls both
pre-PCM sample-peak attenuation and final true-peak normalization; these differ.
`RhythmSettings.overridden()` and `audio.render.render_chunks(..., overrides=...)`
validate a per-render copy without mutating saved defaults.
Production's historical stitching remains unchanged pending S8 authorization.

`config/audition.yaml` lists five F5 profiles; `f5_profile()` resolves private
settings without loading either model. VieNeu creation is rejected by the
audition factory. Production service startup / historical GPU doctor refuse it
while its lifecycle flag is disabled.

## Generic OpenAI speech

Separate `speech` registry, never text-role routing. `fpt-tts-pro` remains
**disabled by default**: endpoint `https://mkp-api.fptcloud.com`, case-sensitive
model **`FPT.TTS-pro`**, credential name `FPT_API_KEY`, default `fci_vietkhoa`,
MP3, speed 1, configurable timeout.

All five official IDs found through plain HTTP documentation reads:
`fci_vietkhoa`, `fci_xuantoan`, `fci_phuongan`, `std_banmai`, `std_quanganh`.
Accept arbitrary valid IDs without API probing or an enum restriction.

- https://marketplace.fptcloud.com/en/models/fpt-tts-pro
- https://marketplace-api.fptcloud.com/api/v2/portal/models/fpt-tts-pro/docs

The public marketplace JavaScript links the documentation endpoint. Transport
requires opt-in, explicit provider/data-policy consent and durable
call/character/USD caps. Reserve **each attempt before HTTP**, including one
429/5xx backoff retry. Failed/uncertain attempts are never optimistically refunded
or automatically replayed after restart; transport errors are redacted.
Binary audio only; no redirects or ambient proxy credentials.

T2b smoke: one synthetic **60–100-character** Vietnamese request, MP3, no
automatic retry. Total authorization including any necessary extra request:
**2 calls / 300 chars / $0.01**, reference **$16.50 / million characters**.
Initial intended total ≤250. No book text, passage/name batches or further FPT
audition. Receipts and uncertain reservations stay under `work/t2b/smoke/`.

### Neo gateway correction

The user clarified that their key was created on **neo.fpt.ai**. The original
Marketplace request returned HTTP 401 (84 synthetic characters); it remains
reserved, not silently discarded. Official migration/API docs identify
**`https://token-api.fpt.ai`** as Neo's gateway, with separate keys from the old
platform. The user explicitly authorized the last 84-character request at the
Neo speech endpoint. Save the URL only in local runtime overrides, keeping
the tracked Marketplace placeholder and both effective profiles disabled.
Total maximum for these two attempts is **168 chars / $0.002772 reserved**.
No third request or format fallback is allowed under this smoke authorization.

- https://docs.fptcloud.com/docs/fpt-ai-factory/onboarding/migrating-from-v1/
- https://docs.fptcloud.com/docs/fpt-ai-factory/services/serverless-inference/tutorials/call-the-api/
- https://docs.fptcloud.com/docs/fpt-ai-factory/services/serverless-inference/tutorials/voice-studio/

Neo's public Voice Studio docs confirm `FPT.TTS-pro` and $16.50 / million
characters. Do not confuse an API gateway URL with the portal's management API.

## Piper inventory and runtime

Pinned `quangdung/Piper_checkpoint`:
`ac466f27429985d3444febcb9ecc13d3cec32fd5`.
Allowed assets **625,640,767 bytes / 625.641 MB**, strict `<2 GB` guard.
Allow `*.onnx`, `*.json`, `README.md`, `*.mp3`; exclude `*.ckpt`, `text.txt`.
Ignored destination `models/piper-vn/`; per-file SHA256s in private download receipt.

- **9 ONNX**: Bảo Hân, Gia Hiếu, Lọ Lem, Mai Linh, Nhật, Quốc Khánh,
  Quỳnh Trang, Tường Vy, Yến Nhi.
- **5 sample-only**: Châu Anh, Chi Nguyễn, Nguyễn Hiếu, Thanh Duy, Thu Minh.
- The card marks Châu Anh as ONNX, but no ONNX exists at this revision.
  Actual assets take precedence; no training conversion is authorized.

Author consent/gated terms are already user-confirmed; token authentication is
separate. Model card **MIT**; Piper runtime 1.4.2 **GPL-3.0-or-later**; ONNX
Runtime 1.32.0 MIT. F5 weights remain **CC-BY-NC-SA-4.0**, personal use.
Python **3.12.16** isolated venv `runtime/lnab-piper`, pins in
`environment/piper-requirements.lock`; bundled espeak bridge/data, no sudo or
system packages, no F5 checkout / lnab-tts modifications.

Discover arbitrary ONNX filenames; sibling `.onnx.json` > folder `config.json`
> root `config.json`. Missing/ambiguous configs fail closed. Native sample rate
is never relabelled. Persistent owned worker, serialized requests/generators,
single intra/inter-op CPU ONNX threads, model reuse across chunks per voice.
CUDA is explicitly rejected, not launched without admission.
Synthesis: volume 1, length scale 1, noise .667, noise-W .8, normalization off.
Upstream public API still clips to [-1,1]; count saturated samples and disclose
this measurement limit. ONNX stochastic operators are not controlled by request seed.

## Listening and validation

Reuse exact frozen T2 19 chunks / six sentences and metadata, no director.
Names Piper A/B, passage A only absent objective Romaji failure. Copy both
existing F5 A anchors, **no F5 GPU rerun**.

- `work/t2b/listen.md`: ordered files and blank notes.
- `work/t2b/report.md`: smoke receipt, licences, hashes and passage metrics.
- `work/t2b/renders.json`: exact cache identity, native rate, wall/CPU time,
  RSS/VRAM, failures/retries, attenuation/normalization receipts.
- Preservation manifests cover every pre-existing T2 file, F5 checkout, frozen
  artifacts and existing environment distribution metadata.

Final-MP3 metrics: duration, internal pauses ≥150 ms, pause share, common-text
word-unit/voiced-second proxy. RTF uses unique raw generated duration.
F5 inference numbers are historical T2. Human fluency and narrator ranking remain
pending. Optional CPU ASR may be skipped.

Synthetic tests use temporary secret stores, local mock HTTP and synthetic
Piper/audio fixtures: no live calls or real keys. Privacy audit rejects tracked
local YAML, common literal API/Bearer tokens, absolute home paths, and insecure
secret-store permissions, including an exact staged-index audit.

## Completed packet — 2026-12-21

The user paused for a safe shutdown on December 18, then resumed and corrected
the stored HF token's gated-read permission. The pinned **25 allowed files /
625,640,767 bytes** are downloaded and individually hash-verified. No training
checkpoint was fetched. All **14** folders are classified dynamically; all
**9** actual ONNX voices loaded and rendered successfully using root `config.json`.
Every voice outputs native **22,050 Hz**; the larger Nhật ONNX also uses that rate.

**30 listening MP3s:** 18 Piper names A/B, 9 Piper passage A, 2 unchanged copied
F5 anchors, and 1 FPT synthetic smoke. Format/hash QC passes for all: 48 kHz
mono, 128k. Exact frozen T2 chunks and paragraph metadata were reused. No F5
inference, director, passage B, optional ASR or production S8 run.

### FPT final receipt

Exactly **2 calls / 168 synthetic characters / $0.002772** conservatively
reserved, including the original 401. The user-authorized final Neo response
was **HTTP 200**, **audio/mpeg**, native **22,050 Hz mono**, **3.794603 s**.
Final processed MP3 is **3.432396 s**. Decoding, approved trimming and two-pass
normalization passed. No WAV fallback,
book upload, voice probing or further request. Credentials remain private;
the tracked Marketplace placeholder and effective Neo override stay disabled.

### Passage comparison

Common final-MP3 detector: −45 dBFS, 10 ms frames, internal pauses ≥150 ms.
Proxy = shared expanded-text word units / voiced seconds, not ASR or true
Japanese syllables. RTF uses unique raw generated duration; F5 times are
historical T2. RSS is the owned CPU worker's high-water mark through each render.

| Voice A | Seconds | Mean pause ms | Pause % | Proxy/s | RTF | CPU RSS MiB | Attenuated chunks |
|---|---:|---:|---:|---:|---:|---:|---:|
| F5 author demo | 134.11 | 310.2 | 12.26 | 5.32 | 0.176 | — | 19 |
| Piper Bảo Hân | 147.78 | 333.8 | 7.68 | 4.64 | 0.064 | 382.1 | 1 |
| Piper Gia Hiếu | 143.55 | 352.2 | 12.02 | 5.07 | 0.064 | 375.5 | 0 |
| Piper Lọ Lem | 134.78 | 354.4 | 6.57 | 4.96 | 0.065 | 369.7 | 0 |
| Piper Mai Linh | 156.10 | 391.2 | 6.27 | 4.21 | 0.063 | 470.6 | 0 |
| Piper Nhật | 125.66 | 348.1 | 14.40 | 6.02 | 0.489 | 401.4 | 0 |
| Piper Quốc Khánh | 138.49 | 343.3 | 10.66 | 5.13 | 0.064 | 370.3 | 17 |
| Piper Quỳnh Trang | 154.36 | 391.8 | 15.23 | 4.79 | 0.064 | 459.6 | 0 |
| Piper Tường Vy | 129.13 | 343.4 | 10.11 | 5.33 | 0.065 | 361.7 | 0 |
| Piper Yến Nhi | 123.82 | 346.2 | 7.27 | 5.55 | 0.065 | 369.6 | 0 |

Piper VRAM **0 MiB**, synthesis failures/retries **0/0** for every voice.
F5 native rate **24,000 Hz**; historical F5 engine-wide sampled service peak
**2,142 MiB**, not an anchor-only measurement (anchor Torch reserved peak
**792 MiB**). Historical F5 CPU RSS is unavailable; no model was reloaded to
manufacture that measurement.

**The ~200 ms target remains unmet:** Piper 334–392 ms versus F5 anchor 310 ms.
Low pause share is not proof of fluent/intelligible narration. Choose by listening;
no automatic narrator ranking or production selection is made.

### Runtime, loudness and preservation

**261 unique Piper chunks**: two name-A sentences exactly match passage-A chunks
and are reused per speaker;
**1,813.177 s** raw audio, **195.858 s** synthesis wall / **195.912 s** synthesis
CPU. Each speaker's worker loaded one model and reused it throughout its chunks.
Two separate synthetic local checks also verified persistent reuse; these are
not part of the book packet or its inference totals.

Detached pipeline: **246.349 s wall / 254.599 s CPU**, rounded **1.1G cgroup**
peak (not individual worker RSS). No GPU service launched; all owned workers stopped.
Piper API saturation count **0**; logged attenuation remains in per-file receipts.

Loudnorm's pre-encoder output is **−16.07 to −15.94 LUFS**, true peak ≤−1.5 dBTP.
Lossy encoding changes the meter result: all final passage files, including
the copied anchor, measure **−16.50 to −16.38 LUFS** (anchor **−16.50**).
Across all 30 MP3s, including short names/smoke: **−17.14 to −16.37 LUFS**,
**−2.36 to −1.60 dBTP**. Targets are not claimed as exact post-codec readings.
The approved shared two-pass policy and unchanged anchor are retained;
per-file post-codec readings are in `work/t2b/packet-qc.json`.

All **12,983 protected files** remain hash-identical, no new T2/clone files,
and existing environment freezes match. Secrets/local config, model assets,
book text, audio and lexicons remain excluded from public Git. **536 tests**,
Ruff **0.14.2** and all three dependency checks pass. The staged public-tree audit
checks **214 files**, including private-phrase and secret-file permission guards.
Production translation, approvals and STALE handling remain unchanged.
After commit/push, **STOP for user listening review**.
