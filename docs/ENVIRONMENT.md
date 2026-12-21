# M0 environment — verified 2026-12-08

## Machine

| Component | Observed |
|---|---|
| OS | Ubuntu 26.04.1 LTS, x86_64 |
| Kernel | 7.0.0-44-generic |
| CPU | AMD Ryzen 7 5700X, 8 cores / 16 threads |
| Memory | 30 GiB reported usable RAM (32 GB installed), 8 GiB swap |
| GPU | NVIDIA RTX 5060 Ti, 16,311 MiB |
| Driver | 595.99.02; nvidia-smi reports maximum CUDA compatibility 13.2 |
| Actual inference CUDA runtime | 12.8 (bundled binaries / PyTorch wheel) |
| CUDA toolkit / nvcc | Not on PATH; not needed for these precompiled runtimes |
| Desktop VRAM baseline | 417 MiB |
| Free workspace disk | Initially 74 GiB; 64 GiB at acceptance run |
| Conda | 26.3.2 (Miniforge) |
| Git | 2.53.0 |

No sudo, system packages, driver changes, GPU clock changes, or unrelated process
termination. The pre-install probe was shown to the user before installation.

## Three isolated conda environments

All three use **Python 3.12.16** from conda-forge.

| Environment | Installed role / key exact versions |
|---|---|
| `lnab` | Editable ln-audiobook 0.1.0; PyMuPDF 1.28.2; httpx 0.28.1; pydantic 2.14.4; PyYAML 6.0.4; typer 0.29.3; rich 14.3.4; pytest 9.2.0; conda ffmpeg 9.1.0 (`gpl_h6aad29e_901`) |
| `lnab-llm` | Python/pip base; native llama.cpp 1.1.1-dev, build **b13069**, commit **aace1f594**, GNU 13.3.0 build. Binary + shared libraries live in ignored `runtime/llama/`, launched with this environment's PATH and explicit local CUDA library path. No Python LLM binding or second PyTorch stack. |
| `lnab-tts` | vieneu **3.8.5** from PyPI; torch **2.8.0+cu128**; torchaudio **2.8.0+cu128**; transformers **4.57.6**; numpy **2.3.4**; onnxruntime **1.24.4**; sea-g2p **0.9.1**; soundfile **0.13.1**; safetensors **0.7.0**; triton **3.4.0**; nvidia-nccl-cu12 **2.27.3** |

The existing VieNeu checkout / virtualenv was inspected but not modified.
Its known-working versions constrained the new installation. The checkout's uv
override selected NCCL 2.30.4, conflicting with torch 2.8's declared 2.27.3:
the new environment follows **torch's declared dependency**. `pip check` passes.

The SDK transitively installs Gradio/FastAPI; M0 does not use them or start a UI.
The M0 speech adapter uses `http.server`, one process, one consented narrator,
loopback only. The orchestrator communicates through HTTP.

### Blackwell evidence

`torch.cuda.get_device_capability(0)` → **(12, 0)**.
`torch.cuda.get_arch_list()` includes **sm_120** (also sm_70/75/80/86/90/100).
A CUDA bf16 matrix multiplication returned finite output. The actual cloned-voice
smoke test then passed on CUDA; this is stronger evidence than the driver banner.
Qwen inference used 6,684 MiB service-process VRAM and completed text/vision tests.

## Assets, revisions and licenses

| Asset | Exact source / revision | License |
|---|---|---|
| Qwen3.5-9B | Original: `Qwen/Qwen3.5-9B`; used quantization: `unsloth/Qwen3.5-9B-GGUF` revision `3885219b6810b007914f3a7950a8d1b469d598a5`; `Qwen3.5-9B-Q4_K_M.gguf` + `mmproj-F16.gguf` from the same revision | **Apache-2.0** model weights |
| VieNeu-TTS v3 Turbo | `pnnbao-ump/VieNeu-TTS-v3-Turbo` revision `61b85e3d937fbbacb387714180e8182823512523`; `update/model.safetensors`, matching tokenizer/config, speaker encoder and denoiser | **Apache-2.0** model package, per the card at this revision |
| MOSS codec | `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano` revision `6aa02b01e445cc585582cf0ba480bc3ea6c8dd68` | **Apache-2.0**, per linked model documentation |
| llama.cpp | Official b13069 Ubuntu x64 CUDA 12.8 binary release and matching cudart archive | MIT code; bundled NVIDIA runtime has its own terms |
| VieNeu SDK | PyPI `vieneu==3.8.5` | Apache-2.0 code |

The VieNeu license covers the released model assets, **not rights to arbitrary
reference voices**. User permission for the supplied narrator was explicitly
confirmed before cloning. Reference clips, embeddings, generated audio and book
content remain ignored. No book content or voice data was sent to an external
inference service.

TTS and codec files were hardlinked from existing cached snapshots into `models/`.
Do not modify these files in place: a hardlink shares the underlying bytes.
MOSS custom Python model code is also revision-pinned and inventoried.

### Download / disk accounting

| Newly fetched binary/model payload | Bytes |
|---|---:|
| Qwen Q4_K_M | 5,680,522,464 |
| F16 multimodal projector | 918,166,080 |
| llama.cpp CUDA binary archive | 230,505,343 |
| cudart archive | 594,373,584 |
| **Model/runtime total (exact)** | **7,423,567,471** |

Additional known downloads: conda package plan approximately **192.4 MiB**;
PyPI approximately **0.51 GB** including NCCL, Triton, vieneu and orchestrator
wheels. Most PyTorch dependencies came from the existing uv cache.
Total payload is approximately **8.2 GB**, comfortably below the approved
**14 GB**. This is package-payload accounting, not a packet-level network meter;
metadata and retries add some traffic. Interrupted model downloads resumed rather
than starting over. No additional model family or fallback model was downloaded.

## Locks / recreate

- `environment/{lnab,lnab-llm,lnab-tts}.yml`: conda `--from-history` exports.
- `environment/*.conda.lock.txt`: exact conda URLs/builds.
- `environment/*.pip.freeze.txt`: raw `pip freeze --all`.
- `environment/*.pip.lock.txt`: same versions, normalized to portable `==`
  requirements instead of conda feedstock build paths; project editable path `-e .`.
- `environment/assets.lock.json`: download URLs, sizes and SHA256; checked against
  Hugging Face LFS OIDs and GitHub release digests.
- `environment/tts-assets.lock.json`: all reused TTS/codec file hashes/revisions.
- `environment/tts-known-good.constraints.txt`: original working dependency
  versions, with the explicit NCCL correction described above.

From repository root, after reviewing download sizes/consent:

```bash
bash environment/setup.sh --install
python environment/fetch_assets.py
python environment/verify_assets.py
conda activate lnab
lnab doctor --pdf "/path/to/your/book.pdf" --page 11 --voice-consent
```

The setup script replays exact conda locks when creating a missing environment.
For a new machine, acquire the TTS/codec snapshots at the revisions above into the
local paths in `config/default.yaml`; their hashes are inventoried, but private
assets are never bundled. T1c uses presets without any reference clip; configure
`tts.voice` explicitly for approved production audio.
Existing environments are not silently recreated.

## Sources verified before use

- [llama.cpp b13069 README](https://github.com/ggml-org/llama.cpp/blob/b13069/README.md)
  and installed `llama-server --help` / `--version`.
- [llama.cpp server API](https://github.com/ggml-org/llama.cpp/blob/b13069/tools/server/README.md).
- [Qwen3.5-9B card](https://huggingface.co/Qwen/Qwen3.5-9B).
- [Pinned quantized model](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5).
- [VieNeu current README](https://github.com/pnnbao97/VieNeu-TTS/blob/main/README.md),
  existing checkout source and installed 3.8.5 API.
- [Pinned VieNeu model card/license](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/blob/61b85e3d937fbbacb387714180e8182823512523/README.md).

## A1 verification — 2026-12-08

No environment or model changes. Existing locks remain valid; `pip check` passes.
A1 uses the existing orchestrator dependencies plus Python's standard-library
ZIP/XML, hashing, file locks and SQLite (runtime **3.55.0**).
PyMuPDF extraction/TOC APIs and Typer commands were exercised with original
synthetic fixtures; the current documentation/spec sources are in `docs/A1.md`.
Ruff **0.14.2** was run from an existing uv cache executable, without installation.
No Q6_K download, model load or co-residency experiment was performed.

## A2 development dependency

Ruff **0.14.2** is now pinned in the `dev` extra and installed in `lnab`
(13.3 MB wheel, plus small package metadata). Orchestrator pip freeze/lock records
include it. No conda/system/model changes were made for this dependency.

A2 otherwise reuses the M0 runtime/model versions and environment locks. Existing
VieNeu 3.8.5 factory/infer source was inspected (Vieneu is a factory function, not
a class), and the local adapter was exercised with an authored synthetic fixture.
Installed ffmpeg 9.1.0 loudnorm help and a measured two-pass MP3 export verified
the filter/encoder behavior. llama.cpp b13069 server documentation and actual
`/apply-template`, `/tokenize`, chat and reasoning-off behavior were exercised.
Editable project metadata was refreshed locally without installing dependencies.
No model weights, projector, codec, narrator or GPU driver were changed.

## Translation v2 V5 — 2026-12-09

No installation, download, dependency/lock change, system package or driver
change. Existing llama.cpp b13069 (`aace1f594`) help/API behavior was reverified.
Measured text-only Q4_K_M at 8k/16k/32k, one slot, GPU layers 99, batch 2048,
physical batch 512, eight generation/prefill threads, F16 K/V, flash attention on,
automatic fitting/context shifting/prompt caching disabled. No projector loaded.

Selected **32,768 context**, thinking off. Peak service/total GPU memory was
6,234/6,934 MiB, with minimum actual free memory **8,914 MiB**. The driver reserves
memory, so actual free memory—not total minus used—is the headroom measure.
The service released memory back to desktop baseline (658 MiB used at final check).
All observed desktop C+G processes were preserved; unknown compute workloads are
refused. Doctor, worker and benchmark use the existing shared GPU lock.

A separate sequential analysis-only `--reasoning on --reasoning-budget 256`
profile returned reasoning separately from final JSON. Default translation and
analysis selection remains thinking off. The runtime warns that setting
enable_thinking through CLI template kwargs is deprecated; canonical --reasoning
flags are present and actual off/on behavior was verified. Disabling cache RAM
also disables idle-slot caching; all measured requests reported zero cached tokens.

Full numeric tables, budget ceilings, projection assumptions and limitations are
in `docs/V5.md` and `docs/DECISIONS.md`. Private logs, outputs and selection live
under ignored `work/v5/`. Production 8k defaults and frozen A2 baselines were not
changed; future v2 stages must load the validated separate context selection.

## V3.1 additive services engineering — 2026-12-14

No package, runtime, model or driver was installed or replaced during Step 1.
Existing three environment locks remain applicable; all three `pip check` runs
pass. Ruff is still **0.14.2**. The new optional `local-tokenizer` extra pins
transformers **4.57.6**, matching the known version, but is not installed in the
orchestrator. Its loader is local-files-only and disables remote custom code.
vLLM is mock-tested only; no `lnab-vllm` environment was created.

New service declarations reference the existing b13069 binary SHA256 and
intentionally blocked live build strings. Verifying those strings and accepting
the approved 27B GGUF require the separate disk/GPU gate and actual bring-up.
Neither model loading nor new asset downloading occurred in Step 1.

### V3.1 approved asset transfer

The sole approved new model is now present and full-file verified:
`Qwen3.8-27B-UD-Q3_K_XL.gguf`, **13,146,393,504 bytes**, from HF revision
`4af51b3542f775b0a8e4b310bfb3f17e01c306c9`, SHA256
`7b20f0679da6f5c6ec7971e241630f44fe1e123e5c99bfea90c433268b355723`.
Separate inventory: `environment/v31-assets.lock.json`. Verification completed
at 2026-12-14 14:32 UTC after one execution-timeout/HTTP-Range resume; only
remaining bytes were fetched. No projector, alternative quant, tokenizer or
other model was downloaded. Existing b13069 and all package environments remain.
Model loading/profile acceptance are separate from download verification.

The user-approved corrected full-budget test accepts **32k / q8_0 KV** using the
existing b13069 runtime. With desktop baseline 484 MiB used, peak total/service
memory was **13,831/13,344 MiB**, minimum free **2,076 MiB** through a request
consuming 23,485 input + 7,168 output tokens. Native prefill/decode was
**869.62/24.44 tok/s** on that synthetic grammar-constrained workload; this is
not the literary-evaluation throughput. No package/runtime changes or additional
download were required. Live build pin: `b13069-aace1f594`.

## V4.0 experiment environments (2026-12-16)

New isolated environments; `lnab`, `lnab-llm` and `lnab-tts` were not modified.

| Environment | Purpose / key versions |
|---|---|
| `lnab-vllm` | Python 3.12.16; **vLLM 0.35.0**, **torch 2.14.0** (CUDA 13.0 wheel), CUDA toolkit 13.0.88 (pip nvcc) + runtime 13.0.96, **transformers 5.25.1**, official `vllm-gguf-plugin` from PR #143 head **5f98395** built from source. Local shims: CUDA 13 `rsqrt` noexcept header patch, `libcudart.so`/`lib64` symlinks, text-only `--language-model-only` path, and a transformers-config import shim because vLLM 0.35 lacks `vllm.transformers_utils.configs.qwen3_5`. |
| `lnab-asr` | Python 3.12.16; **faster-whisper 1.2.1**, ctranslate2 4.9.3, numpy 2.5.5. Model **Systran/faster-whisper-small** (multilingual) in `work/t1/asr`, **1,456 MB** on disk. |

Driver at test time: **620.73.04**, GPU RTX 5060 Ti 16,311 MiB, free disk ~79 GB.
The existing GGUF `models/qwen3.8-27b/Qwen3.8-27B-UD-Q3_K_XL.gguf` was reused
unchanged (sha256 `7b20f067…5723`). No alternate model was downloaded; the only new
weights are the 1.1 GB Qwen2.5-1.5B-Instruct Q4_K_M GGUF used as the small director.

## T1c pronunciation environment (2026-12-17)

Approved user-space additions in `lnab`: **sea-g2p 0.9.1**, **PyVi 0.1.1**,
**wordfreq 3.1.1**, and their small dependencies. No system package or new model
download. All are exact project dependency pins; the expanded pip freeze/portable
lock records every transitive version. Conda history/explicit exports were
recaptured; their package plans did not change. Editable metadata was refreshed
with `--no-deps --no-build-isolation`.

The existing `lnab-tts` SDK remains **VieNeu 3.8.5**, sea-g2p **0.9.1**; neither
TTS nor LLM environment changed. The 62,829,820-byte installed sea-g2p dictionary
is SHA256 `4346e690d0711ebc5231e7a42c5c88aaf6e40377e894b4617c018fd81c6f4096`
in both orchestration and TTS environments. The read-only dictionary adapter
refuses unverified versions/layouts. No dictionary is copied into the repository.
CPU int8 faster-whisper small uses the existing `lnab-asr` cache, with word
timestamps; TTS is released before ASR. Driver remains 620.73.04.

The installed ASR PyAV API rejects faster-whisper's `metadata_errors` keyword
when given a file path. T1c therefore uses the same existing ffmpeg-to-16k-PCM
array path as T1/T1b; no environment change was needed. Synthesis received
explicit torch seeds, but bit-identical output across service lifetimes is not
guaranteed: one exhausted HTTP failure did not reproduce on a diagnostic replay.

## T2 observed environment (2026-12-18)

The user installed their F5 checkout into the existing `lnab-tts` environment
before T2. Observed: F5 **1.0.1**, torch/torchaudio **2.8.0+cu128**, numpy
**1.26.4**, transformers **5.24.1**, Vocos **0.1.0**, torchdiffeq **0.2.5**,
x-transformers **2.31.20**, soundfile **0.13.1**, VieNeu **3.8.5**, sea-g2p **0.9.1**.
This differs from T1c's known-good dependency lock; T2 does not overwrite that
historical lock or install/downgrade anything in the user's environment.

Read-only before/after pip freezes and conda history/explicit exports are private
under `work/t2/`. Existing environment distribution metadata and the F5 checkout,
including user modifications/checkpoint, are hash-snapshotted. Python bytecode,
HF module, matplotlib, jieba and temporary caches are directed away from the
user's checkout/environment. Machine paths are only in ignored local config.

The host-only `audio-eval` extra declares numpy/scipy DSP requirements; installed
host versions already satisfy it, so T2 makes no package installation. F5 model,
vocabulary, architecture and Vocos revisions/digests/licences are in `docs/T2.md`.

## T2b isolated CPU Piper (2026-12-18; resumed 2026-12-21)

Dedicated Python **3.12.16** venv: `runtime/lnab-piper`. PyPI **piper-tts 1.4.2**,
**onnxruntime 1.32.0**, **numpy 2.5.5**; exact transitive versions are in
`environment/piper-requirements.lock`. The Linux wheel's bundled espeak bridge
and data work without sudo or any system package. This runtime is separate
from both the orchestrator and the read-only F5 / `lnab-tts` environment.

The adapter uses one serialized CPU ONNX session with one intra/inter-op thread.
A two-request synthetic local check verified non-empty 22,050 Hz audio and a
single model load reused across requests. No CUDA service is launched.
The pinned allowed Piper assets total **625,640,767 bytes**; only ONNX, JSON,
model card and MP3 samples are downloaded. No training checkpoint or source
installation. Model/card MIT and runtime GPL-3.0-or-later are distinct licences.

Private freezes, model hashes and native-rate/runtime receipts live under
`work/t2b/`. Credentials are dynamically read from the owner-only ignored
SecretStore, never embedded in environment exports or tracked configuration.
FPT smoke is complete and its two-call budget is exhausted; resuming the local
Piper packet must not repeat cloud speech.
