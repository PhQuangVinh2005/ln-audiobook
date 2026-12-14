# Local inference services

Legacy `qwen-local` remains `provider: llamacpp`, with unchanged roles, runtime,
profile, protocol and provenance. Adding service declarations does not migrate
it or invalidate its caches. New entries use `provider: local_openai` and a
service reference. All four default roles remain on legacy Qwen.

## Configuration

`config/models.yaml` contains managed llama-server declarations for the 9B
adapter control and the 27B candidate. Their build strings are pinned to the
observed `/props` value `b13069-aace1f594`; the initial `VERIFY_AT_BRINGUP`
placeholders were deliberate blockers before live verification.
The binary SHA256 is checked without starting a GPU service during
cache/identity inspection; live version is checked at attachment/startup.
Missing weights or a changed binary/weight checksum stop before inference.
Changing the verified service declaration changes only new-provider identities.
STALE is never permission to regenerate.

Service `base_url` is always the **server root**, without `/v1`, credentials,
query or fragment. Dialects append endpoint paths. Loopback is the default;
LAN/tailnet requires explicit `allow_network: true`. DNS for `localhost` must
resolve exclusively to loopback. Redirects and environment HTTP proxies are not
followed. `key_env` is optional and names an environment variable, never a key.

Managed `launch.argv` is a list, not a shell command. Paths are interpreted with
the repository as cwd; `{root}` expands to its absolute path. `${ENV_NAME}`
expands an existing environment variable, with no shell evaluation. Secret
launch environment values must be environment references. No vLLM environment,
package, model or tokenizer is installed implicitly.

New managed server stdout/stderr is suppressed: a server may print request
content, so it is not a safe transport log. Errors contain status/contract
information, not response bodies, headers or credential values. Private stage
inputs and generated candidates are separate explicitly managed artifacts under
ignored `work/`, never HTTP debug logs.

## Dialects and capabilities

All new server-specific behavior lives in `services/dialects.py`:

| Dialect | Readiness | Prompt measurement | Version |
| --- | --- | --- | --- |
| `llamacpp` | `/health`: JSON status `ok` | `/apply-template` then `/tokenize` | `/props` build_info |
| `vllm` | `/health` 200 and served name in `/v1/models` | `/tokenize` messages, template kwargs | `/version` |
| `generic` | served name in `/v1/models` | local HF tokenizer or conservative byte bound | unavailable by standard API |

New clients default to OpenAI `response_format: json_schema`. Only llama may
explicitly opt into `schema_format: llama_legacy` after testing a pinned build.
There is no automatic schema-envelope fallback. Models can explicitly declare
`json_mode` or `prompt_only` for other capabilities. Reasoning fields
(`reasoning_content` or `reasoning`) and `<think>` tags are rejected, not stripped.
Llama gets `cache_prompt: false`; other extras require `extra_body`. Extras
cannot override model, messages, sampling, thinking, schema or credentials.

`thinking_control: template` sends `chat_template_kwargs.enable_thinking`.
For a generic server that rejects that extension, `thinking_control: none`
omits it; use a non-thinking/server-disabled model. Leak rejection still applies.
This option is not used in the R0b/R1 control.

Optional `tokenizer: path/to/local-directory` uses a pinned optional
`local-tokenizer` dependency, `local_files_only=True`, `trust_remote_code=False`.
Tokenizer files participate in provenance. Without it, generic counting uses
the same conservative UTF-8 byte bound and reserve as API adapters, not a
claimed exact token count. Missing native throughput is unavailable, not zero.

## Ownership and GPU admission

Managed services acquire the shared GPU lock, refuse occupied ports, own only
their subprocess group, and require VRAM to return within 256 MiB of their
pre-start baseline on stop. An external service is never launched or stopped.
Before any managed LLM/TTS launch, every declared external service is probed;
any listener, including loading/authentication/error states, means
`stop <service id> first`. Unknown network state fails closed.
The same admission applies to legacy LLM, TTS and doctor launch paths.

Before actual model bring-up, separately check disk and GPU process/memory
admission. An undeclared inference application does not share the repo lock.
Desktop/compositor/remote-desktop/terminal/browser processes are permitted,
without a fixed total-used ceiling. Any other compute process blocks launch.
Record actual used/free MiB before each launch. Ask an inference app's owner
to unload it; never signal it. This V3.1 policy does not change V5 identities
or its earlier measurement policy.

## Commented configuration examples

These are documentation only. vLLM is **mock-tested, untested here**, and must
not be installed during V3.1. Its own future environment would be `lnab-vllm`.
Replace verified runtime/weights metadata explicitly before using an example.

```yaml
# services:
#   vllm-example:
#     dialect: vllm
#     base_url: http://127.0.0.1:18084
#     lifecycle: managed
#     ready_timeout_s: 600
#     runtime_manifest:
#       binary_sha256: <sha256 of this executable>
#       build_string: <exact /version value>
#     launch:
#       argv: [/absolute/path/to/envs/lnab-vllm/bin/vllm, serve,
#              /absolute/path/to/verified-model, --served-model-name, example,
#              --host, "127.0.0.1", --port, "18084",
#              --gpu-memory-utilization, "0.90"]
#       env: {CUDA_VISIBLE_DEVICES: "0"}
#
#   sglang-external:
#     dialect: generic
#     base_url: http://127.0.0.1:30000
#     lifecycle: external
#   lm-studio-external:
#     dialect: generic
#     base_url: http://127.0.0.1:1234
#     lifecycle: external
#     thinking_control: none
#   ollama-external:
#     dialect: generic
#     base_url: http://127.0.0.1:11434  # /v1 is appended, not included here
#     lifecycle: external
#     thinking_control: none
#
# models:
#   - id: external-example
#     provider: local_openai
#     service: lm-studio-external
#     model: exact-name-from-v1-models
#     version: verified-model-revision
#     context_size: 16384
#     max_output: 4096
#     structured_output: json_schema
#     thinking: false
#     key_env: OPTIONAL_LOCAL_SERVER_KEY
```

Paid OpenAI-compatible/Anthropic/Gemini entries are separate: HTTPS, verified
prices/capabilities, environment credentials, data policy, explicit consent and
a durable positive cost cap remain mandatory before sending a paid request.

## V3.1 experiment

R0: legacy 9B. R0b: same GGUF, b13069 and exact executed launch argv, new adapter.
Only translation/refine are mapped; production sampling is unchanged (first
temperature 0/seed 42, retry .15/seed+attempt). Compare L1-L6 and JSON validity
before R1. Stop on material adapter differences; do not tune prompts or start R2.
R1 is the approved 27B file on the new adapter, with measured context/KV changes
reported rather than hidden. Analysis, recent V3 text and target IDs stay frozen;
evaluation has isolated state, no P7, production writes or approvals.

### Updated profile policy and fixed-set entry point

The user replaced the original 16k/32k × f16/q8_0 grid and fixed near-idle
ceiling: use **q8_0 KV**, testing **32k → 24k → 16k** until the largest profile
loads and leaves **at least 700 MiB actual free** throughout a full-budget
request. Keep the approved quant. If 16k fails, stop and ask. A launch or release
failure attributable to a changed desktop baseline permits one fresh-baseline
retry, then stop; no unbounded OOM/relaunch loop.

R0b must use the selected R1 context, 7,168 max output and derived budgets.
For an unconfounded adapter control, R0 uses the same isolated experimental
context/q8_0 profile as R0b, not a modification to the production legacy entry.
The resolved R0/R0b launch argv must still match exactly. Both live schema
envelopes are smoke-tested; the control explicitly uses the legacy envelope,
not an automatic fallback, to avoid mixing schema-envelope and adapter changes.

`fixed-eval freeze --book ID --targets private.json` freezes approximately 60
IDs/reason tags, saved effective analysis/P3 payloads, approved policy and the
original V3 preceding bilingual history. `fixed-eval run --run-id R0 --model ID
--context N` writes solely under `work/v3.1/`. Run R0, R0b, then R1; no R2.
The application gate refuses R1 unless exact L1-L6 counts/coverage and
JSON/schema-validity counts agree and neither control has transport/reasoning
failures. Missing mapping is reported, not treated as correctness.

No generated output from another evaluated passage is appended to history.
Within a passage, P5 edits its own P4 draft, and P6 may make one bounded repair,
as in production; this is not a new prompt or sampling policy. An overflow
stops rather than silently changing the frozen chunks by model.
