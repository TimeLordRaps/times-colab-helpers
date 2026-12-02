# Release tools: MCP, base-model comparison, and GGUF

Everything specific to this model is in **TimeLordRaps/Qwen3.5-9B-3D-AGENT**: native weights, the original generation/render harness, this MCP server, benchmark protocols and verified evidence, and verified GGUF derivatives when available. No separate project GitHub checkout is required. Python packages and the pinned official llama.cpp tools are installed as dependencies.

The native full-parameter step-256 checkpoint is canonical. These additions do not train a model, change the selected checkpoint, or make the repository public. Check [`release_status.json`](release_status.json) for the actually published component states. A protocol, exporter, or pending report is not a completed benchmark or converted model.

## Give a larger agent one MCP tool

The local stdio server exposes exactly:

```text
generate_scene_html(description: string)
```

On success, the tool result contains **one text block containing only the complete HTML document**. There is no Markdown fence, explanation, JSON result wrapper, screenshot, or path in that block. The usual MCP transport envelope still exists. The client should check `isError` and use `content[0].text`. The larger agent does not need to implement the model's chat template, sampling, parsing, or model lifecycle.

The backend loads on the first call and is reused across successful calls. Calls are serialized; a concurrent call gets a busy error instead of allocating another model. There is one generation attempt per call, with no hidden retries or automatic paid services. Blank/oversized prompts, truncated generation, missing EOS, ambiguous HTML, model errors, timeouts, and cancellation never become successful partial documents. The supervisor stops its owned worker process tree on cancellation or deadline.

Generation completion alone does not establish that a scene rendered correctly or fulfilled every requested detail. Start the server with `--validate-render` to require the existing isolated Three.js renderer to succeed before returning HTML. Full raw generation and optional rendering records remain locally under `runs/mcp/`; they are not returned to the calling agent.

### Install once

Use Python 3.11–3.13 with a working pip 22.3 or newer in the Python used to launch setup. Download this private repository using an account with access and pin the verified release commit printed by the release notebook. For example, after `hf auth login`:

```bash
hf download TimeLordRaps/Qwen3.5-9B-3D-AGENT --revision YOUR_VERIFIED_RELEASE_COMMIT --local-dir rl43d-agent
cd rl43d-agent
python release_tools/setup_extensions.py --native
```

`--native` prepares the existing `.venv-harness` for full native inference and its renderer. The MCP/operator environment is separate at `.venv-release`; GGUF conversion, when requested, is separately isolated at `.venv-gguf-convert`. The release environment does not install PyTorch. Setup reuses completed dependency installations and checks each environment with `pip check`.

Setup creates these environments without relying on `ensurepip`, then uses the
launching Python's pip to install pip into the selected environment when needed.
It also repairs a partially created environment whose Python exists but whose
pip is missing or broken. The installer verifies the target Python belongs to
the intended isolated environment before installing packages. This uses pip's
documented [`--python` option](https://pip.pypa.io/en/stable/topics/python-option/).

For a GGUF-only consumer, avoid downloading the native weight shards:

```bash
hf download TimeLordRaps/Qwen3.5-9B-3D-AGENT --revision YOUR_VERIFIED_RELEASE_COMMIT --local-dir rl43d-agent --exclude "*.safetensors"
cd rl43d-agent
python release_tools/setup_extensions.py
```

This requires a published, verified `gguf/RECIPE_SHA/gguf_manifest.json`. It retains the exact tokenizer, native manifest, small model metadata, original harness, and extension tools. Optional rendering needs `python release_tools/setup_extensions.py --render`; Linux systems missing browser libraries can explicitly add `--with-system-deps`.

### Generate the client configuration

On Linux/macOS, use `.venv-release/bin/python`. On Windows, use `.venv-release\Scripts\python.exe` in the commands below. The generated configuration contains absolute paths for the current checkout:

```bash
.venv-release/bin/python -m release_tools.mcp_server --backend native --print-client-config > mcp_client_config.json
```

For the smaller GGUF backend on an NVIDIA machine:

```bash
.venv-release/bin/python -m release_tools.mcp_server --backend gguf --llama-backend cuda --print-client-config > mcp_client_config.json
```

The configuration generator selects the exact recipe-addressed GGUF manifest automatically. Use `--llama-backend cpu` for explicit CPU inference. The setup/bootstrap supports only the platforms listed by the pinned llama.cpp asset manifest; an unavailable GPU/platform combination is an explicit error. Copy the generated `mcpServers` entry into the larger agent's MCP client configuration. The local server needs no HF token after the selected model and dependencies are downloaded.

The resulting entry has this shape, with actual paths generated automatically:

```json
{
  "mcpServers": {
    "rl43d-scene-agent": {
      "command": "/absolute/path/rl43d-agent/.venv-release/bin/python",
      "args": ["/absolute/path/rl43d-agent/release_tools/mcp_server.py", "--backend", "native"],
      "cwd": "/absolute/path/rl43d-agent"
    }
  }
}
```

The MCP client owns the server process; do not start a second copy manually. A small example client is included:

```bash
.venv-release/bin/python -m release_tools.mcp_client_example "An interactive solar system with orbit controls" > scene.html
```

For GGUF, append `--backend gguf --llama-backend cuda`. The example writes only HTML to stdout and diagnostics to stderr. A failed call exits nonzero and produces no successful scene document.

There is **no fixed output-token cap** and no default generation deadline.
Native inference uses the verified model's remaining context after the complete
prompt; GGUF defaults to the same verified model context. Generation ends at
EOS. `--max-new-tokens`, `--max-seconds`, and the GGUF `--context-size` are optional
operator limits, recorded in every attempt. A smaller explicit context never
truncates the prompt. Exhausting any limit is an error, never successful HTML.
The initial model-loading timeout remains 1,200 seconds (`--load-timeout`).

Long contexts need additional memory and may run for a long time. Choose an
explicit budget when your hardware requires it; the server does not silently
lower the budget. Client cancellation still terminates its inference worker and
owned llama-server. The included example client has no hidden 2,000-second read
timeout; other MCP clients may need their own timeout settings adjusted. With an
explicit generation deadline, the worker also has a process deadline and a small
shutdown allowance. Rendering, if enabled, has a separate bounded allowance.
Native CPU inference requires explicit `--device cpu`.

The final HTML extractor first separates one correctly closed thinking block.
HTML examples inside thinking no longer cause the final document to be rejected.
Malformed, nested, orphan, or unclosed thinking delimiters remain failures. A
successful MCP call returns only the final HTML, preserving script contents.

## LLM-as-judge: trained checkpoint versus its exact base

The comparison is against the immediate pre-fine-tuning base:

| Role | Exact identity |
|---|---|
| Base | `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` at `1f09ddcc1a0ea45751ae0dfe2af20d533168c46f` |
| Trained candidate | This repository's full native step-256 checkpoint, original Drive manifest SHA256 `a6c8d6bbcce3aef96965600d5127579e306fcc46e2226553a4a000fda48dea44` |
| Original judge | `Qwen/Qwen3.8-27B` at `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| Published native byte source | HF commit `545a8d84b8d17a48c73504442754134e7d13cc16` |

The original scientific workflow already defines 16 held-out tasks with seeds 3407, 3408, and 3409: **48 matched pairs, 96 generations**. This extension mirrors that evidence instead of restarting expensive generations. The original candidate identity is retained; the publication records separately establish byte equivalence to the native HF files.

The original protocol uses task-derived frozen rubrics, per-model judgments, and blinded A/B judgments in both candidate orders. Invalid responses, low-confidence judgments, and order disagreements remain unknown rather than becoming ties or zero scores. Repeated seeds are grouped by task for uncertainty estimates. Rendering/syntax failures are reported alongside judge coverage, ties, wins, and losses. A pending or incomplete comparison has no invented headline score.

When original artifacts exist, the repository receives reports, protocol/configuration, original raw records and judges, source HTML, screenshots, hashes, and a portable evidence index under `benchmarks/original/<protocol_sha>/`. Original records are not rewritten; the separate index resolves their historical artifact paths. The importer reads only the known project's managed Drive manifests and `v6_benchmarks/` objects. It does not enumerate the whole Drive or fetch checkpoint weights.

Validate a downloaded evidence bundle:

```bash
.venv-release/bin/python -m release_tools.benchmark verify --bundle benchmarks/original/PROTOCOL_SHA
```

### Optional independent rejudging

An evaluator can rejudge the released generations with an explicitly chosen OpenAI-compatible judge endpoint. This is a **new consumer rejudging protocol**, not a replacement for the original scientific run. It never reruns training or the two 9B models.

```bash
export JUDGE_API_KEY="your-provider-key"
.venv-release/bin/python -m release_tools.benchmark rejudge \
  --bundle benchmarks/original/PROTOCOL_SHA \
  --output my_rejudge_run \
  --endpoint https://your-provider.example/v1/chat/completions \
  --judge-model YOUR_INDEPENDENT_JUDGE \
  --judge-revision YOUR_KNOWN_REVISION \
  --mode vision
```

Vision mode submits the actual released captures. Use `--mode code` only for source/rubric judgment without a visual-quality claim. Endpoint credentials are not written to evidence or forwarded to redirected hosts. A declared model/revision is recorded honestly; an endpoint's served weight bytes cannot be attested by its name alone. The judge must support the requested response format; the optional `--response-format json_object` remains subject to the same strict local schema validation.

The rejudge records both blind candidate orders, raw responses, unknown/error outcomes, ties, task-cluster intervals, and an identical-input control. Interrupted requests with uncertain outcomes stop for inspection instead of silently buying duplicate requests. Completed exact requests are reused. Review the result with:

```bash
.venv-release/bin/python -m release_tools.benchmark report --output my_rejudge_run
```

These calls may incur the selected provider's charges. They are never started by MCP generation, setup, or the default release companion.

## GGUF support and its boundaries

The exporter produces one Q4_K_M derivative, with a matching vision projector only when its separate conversion and validation succeed. Native safetensors remain canonical. Intermediate BF16 text GGUF, optimizer states, training checkpoints, and repeated quantization variants are not uploaded to HF. Completed derivative bytes, hashes, exact native source, conversion recipe, metadata checks, and actual short CPU inference smoke results are recorded in `gguf/RECIPE_SHA/gguf_manifest.json`.

The recipe pins official llama.cpp release `b12774`, source commit `171527522610996f5f0acf12334e185156ca8f44`. Official binary/source archives are verified by size and SHA256; no user-managed secondary GitHub project is required. The converter runs in an isolated CPU environment, uses temporary-file/lazy weight processing, and excludes the MTP head from ordinary inference.

**Tokenizer correction:** this exact distilled model's tokenizer uses Qwen2 splitting plus NFC normalization, while the pinned upstream fingerprint classifies it as `qwen35`. The export makes a narrowly asserted metadata correction to `tokenizer.ggml.pre=qwen2`. Our GGUF CLI/MCP path uses the exact local Transformers tokenizer and chat template, then sends token IDs to the owned llama-server. It does not silently retemplate, truncate, or retokenize the prompt. Actual upstream tokenization probes passed nine HTML/Unicode/thinking cases after the correction and NFC normalization.

A third-party client that sends raw text directly to llama.cpp must apply the matching NFC normalization and exact template; unmodified arbitrary text clients are not claimed to have full tokenizer parity. Quantization can also change model outputs. Tokenizer/conversion smoke checks are not evidence that GGUF matches native benchmark quality. The default MCP tool accepts a text description, not image inputs; a projector's presence does not add an image-input MCP contract.

**Runtime template verification:** the original native template and the template
embedded in GGUF remain byte-exact. Pinned llama.cpp exposes its parsed template
through `/props`: its [Jinja lexer](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/common/jinja/lexer.cpp)
normalizes line endings and removes exactly one terminal newline. The exporter
and consumer verify that precise runtime representation, reject other changes,
and record both source hashes. The canonical Transformers prompt/token-ID path
is unchanged. This validation correction preserves the conversion recipe, so
completed conversion stages with matching size/SHA receipts are reusable.

Run the standalone GGUF consumer with the same canonical prompt/tokenizer path:

```bash
.venv-release/bin/python -m release_tools.gguf run \
  --manifest gguf/RECIPE_SHA/gguf_manifest.json --tokenizer-dir . \
  --prompt "An interactive solar system with orbit controls" \
  --output runs/solar_system --backend cuda
```

`run` performs generation and the existing local renderer check. Use `generate` instead when only generation is wanted. Each command requires a new output directory, preserves raw attempts, and reports its actual completion status.

## Owner: publish the additions

Use the separate **V6.6.20 Release Additions Run All** notebook. It uses the already verified native HF checkpoint and leaves the existing scientific notebook untouched. It publishes this small tool package first, converts/verifies/publishes GGUF independently, and then reads original benchmark evidence from the project's Drive folder. Google authorization for that read happens in the foreground notebook. Pending evidence is published as pending; it does not erase a successful GGUF or MCP package publication.

The equivalent operator commands are:

```bash
python release_tools/setup_extensions.py --export
.venv-release/bin/python -m release_tools.publish_extensions --output release_publication --preflight-only
.venv-release/bin/python -m release_tools.publish_extensions --output release_publication
```

Only the owner-authorized private target is accepted. Native file identity and current repository state are verified before commits. The publisher uploads only its new declared artifacts, preserves the original harness/native files, uses commit compare-and-swap, reconciles a lost commit response, and verifies uploaded bytes. It does not delete repositories, alter visibility, buy storage, upload full training checkpoints, or loop indefinitely on quota failures.

Large original training/recovery artifacts continue to use the existing Drive workflow. GGUF conversion scratch is temporary runtime storage; after verified publication, the durable derivative is in this same private model repository. A failed upload retains local output for retry and reports the failure. The notebook must remain connected until its publication receipt confirms success.

## Verification status

The shipped audit distinguishes CPU contract tests, actual dependency/tool probes, real model conversion/inference, and remote publication. The MCP protocol tests use clearly labeled deterministic fixtures and real SDK stdio communication; they do not claim to have run the 9B model. Inspect the manifest and the latest per-component publication receipts for actual converted bytes and completed comparison results.

Primary dependency documentation: [MCP Python SDK tools](https://py.sdk.modelcontextprotocol.io/servers/tools/), [MCP client result contract](https://py.sdk.modelcontextprotocol.io/client/), and [pinned llama.cpp source](https://github.com/ggml-org/llama.cpp/tree/171527522610996f5f0acf12334e185156ca8f44).

## RL/RSI experiment

The same repository also contains an explicitly invoked, full-parameter HTML
validity and frozen-MiMo-render-feedback experiment. See [the experiment guide](RLVR_RSI.md)
and [Run all in Colab](https://colab.research.google.com/drive/1fzOd77s6Fk1jwGK__dGHyj-Qf4Ur32Hd).
Consumer setup and MCP invocation do not start training. The experiment continues
from the original step256 policy, saves recovery state to the owner's Google
Drive, and publishes compact reports without replacing the private native/GGUF release.
