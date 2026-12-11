# Model registry and safe switching

Every role defaults to **Qwen3.5-9B Q4_K_M**, 32,768 context, thinking off.
Fallback is **off**. No API key or network is required for local Qwen.
The frozen A2 compatibility path retains its 8k limits/default generation;
new analysis and future v2 passes use registry limits.
Translation/summary identities now also include the provider fingerprint. An
older A2 identity without it becomes STALE on a translation/resume check; this
does not change its saved output or authorize regeneration. V2.4's analysis-only
acceptance does not inspect or change A2 job identities.

## Add a model

1. Add a `models` entry to `config/models.yaml` with a unique `id`, `provider`,
   `model`, `model_name`, pinned `version`, `context_size`, `max_output`,
   `structured_output`, `thinking_support`, `thinking`, and `sampling`.
2. Local `llamacpp` models use a GGUF path; the common service pool unloads the
   previous owned service before loading another under the same GPU lock.
   No model download is automatic.
3. API models additionally require HTTPS `base_url` without embedded secrets,
   `key_env` (an environment-variable NAME), `cost_per_million.input/output`,
   `data_policy`, and `verified: true` only AFTER verifying metadata, capabilities,
   current prices and book-data retention/training/region terms.
   Commented examples are placeholders, not working profiles or guessed prices.
4. Change one role mapping:

   ```yaml
   roles:
     analysis: {model: qwen-local, fallback: {mode: off}}
     translation: {model: qwen-local, fallback: {mode: off}}
     refine: {model: qwen-local, fallback: {mode: off}}
     review: {model: qwen-local, fallback: {mode: off}}
   ```

   `analysis` serves E1/E1b/P2; `translation` serves current A2 and future P4.
   `refine` and `review` are available for future P5/review callers, not new
   translation/refinement passes implemented by this change.
5. Optional per-family `overlay` names a repository-relative prompt file.
   Keep the shared prompts provider/model-neutral. An overlay's hash is part of
   provenance; do not put secrets or book text in overlays.

Per-run analysis override:

```sh
lnab analyze BOOK --action analyze --model-role analysis=MODEL_ID
```

Synchronous `translate`, `resume` and `run` accept `--model-role`,
`--model-run-id` and `--model-cost-cap` too. Queue submissions reject these
per-run options rather than silently dropping them; registry roles still apply.
This describes the interface, not authorization to execute translation in V2.4.

A changed provider/model/version/profile/capability/sampling/overlay/route marks
affected work STALE. Inspect the reason/range; only explicitly authorized
`--regenerate` may rerun. It does not approve a chapter or start V3.

## Common provider interface and budgets

Production text stages use `RoleProvider.request(prompt, payload, schema, budget)`,
not backend clients. Responses include content, finish reason, token usage,
seconds, cost and actual provider/model/version/profile provenance. E1/E1b/P2
requests/calls and chapter/window outputs retain provenance; A2 has a compatibility
`chat` facade over the same request interface. Doctor/context benchmarks remain
explicit backend diagnostics, not production passes.

Budgets are derived from the selected model:

- Reserve: `max(256, context_size // 16)`.
- Output: the entry's `max_output`.
- Input: context minus output and reserve.
- Planned input: input minus `min(1024, input // 16)` for retry headroom.

This reproduces the accepted default Qwen profile's 23,552 input / 7,168 output /
2,048 reserve and 22,528 planned input without those constants in pass code.
Local token measurement is native. API counting uses a conservative UTF-8 byte
bound plus protocol/schema overhead, never a remote tokenizer.

Structured output:

| Capability | Request adaptation |
| --- | --- |
| json_schema | Native llama.cpp schema; OpenAI-compatible response schema; Anthropic forced result tool; Gemini responseJsonSchema |
| json_mode | Provider JSON MIME/mode where available, plus schema in prompt |
| prompt_only | Schema/instruction in prompt, no native schema requirement |

Every inference result still undergoes strict local schema and pass-semantic
validation. Retrying an invalid response does not bypass evidence/ID checks.
Remote adapters are covered with mock HTTP transports, **not live-provider
certification**. Verify a provider's precise API/model support before use.
Unverified API thinking controls fail closed; default Qwen thinking is off.

## Fallback, disabled by default

- `off`: never choose another model, even after failures.
- `manual`: explicitly select a model for the run with `--model-role`, or set
  `--model-window ch003/w0002=MODEL_ID` (chapter-only `ch003=MODEL_ID` also works).
  Window routing requires the role's fallback mode to allow manual routing.
- `on_failure`: configure `model`, `after_failures`, and a positive `cost_cap`.
  Only the failing call/window routes after the threshold; unrelated windows use
  the primary. Each invocation is bounded, and all attempts retain provenance.

Example structure (not an enabled configuration):

```yaml
fallback:
  mode: on_failure
  model: VERIFIED_FALLBACK_ID
  after_failures: 3
  cost_cap: "1.00" # User's chosen allowance, NOT a model price.
```

The primary remains unchanged. Routes/policies enter the cache identity; do not
switch silently inside a cached stage. Explicit per-window choices are recorded.

## Paid-provider safety

**Ask the user before first paid use of any provider/data policy.** Merely
configuring an API entry or having an environment key is not consent.
Without a permission record the request stops before the network.
Only after explicit user authorization:

```sh
lnab models-authorize-provider MODEL_ID --confirm-paid --confirm-data-policy
```

This records consent under ignored `work/model-permissions.json`; it sends
**zero requests** and is separate from knowledge/chapter approval.
Never run it on the user's behalf without their explicit paid/data consent.

Supply keys only through the configured environment variable, never YAML/CLI
arguments. Keys/headers/raw provider errors are not recorded; returned content
is redacted for the active key.

Every API run also needs both a stable ledger ID and a hard cap:

```sh
lnab analyze BOOK --action analyze --model-role analysis=VERIFIED_ID \
  --model-run-id user-chosen-run --model-cost-cap 1.00
```

Amounts are USD; prices are user-verified per one million input/output tokens.
The caller reserves the maximum conservative input+output charge BEFORE the
request. Usage can reduce a reservation only after a successful accounting
response. Errors/crashes/missing usage retain the upper-bound reservation.
The cumulative ledger lives under `work/model-costs/RUN_ID.json`; reusing the
same ID resumes without resetting spend. A known/uncertain billed call is never
blindly sent again. Reconcile uncertain charges with the provider before any
manual repair; do not delete the ledger or choose a new ID to bypass a cap.
Ledger access is serialized by the application's library lock.
The original cap is stored durably; supplying a different cap is rejected.
Impossible provider usage blocks the entire run pending reconciliation.

Cap exhaustion stops cleanly before a request, preserving local checkpoints.
Raising a cap requires a new explicit user decision; provider billing is outside
this program's control, so unknown charges are conservatively retained. Automatic
SDK/HTTP retries are disabled. Fallback has an additional cumulative cap.

V2.4 acceptance uses local Qwen only. **No API consent, paid call, automatic
fallback, translation, audio or chapter approval is authorized by V2.4.**

## Reusing older E1/E1b

P2-only analysis may reuse immutable V2.2 E1/E1b under a narrow compatibility
bridge: exact old source/prompt/profile identity, unchanged measured Qwen weights/
runtime/version/limits, no overlay and no fallback/window route. These old
artifacts retain their original metadata; they are not rewritten with a new
model claim. A model switch invalidates this bridge. Newly executed E1/E1b
and all V2.4 P2 work use provider-aware identities and actual-call provenance.

P2-only mode also retains the completed extraction's original style/bootstrap
identity after approved downstream knowledge/style edits. Source, model/profile,
stage version and extraction/rubric prompt hashes must still match. The old E1
identity and outputs are not rewritten, and E1/E1b cannot silently regenerate.
The current downstream P2 style, approved knowledge and manual-override
fingerprints enter its separate versioned identity.
