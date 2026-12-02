# Agent setup and operation

This Hugging Face model repository contains the full native model and its consumer
harness. Use the files in this repository. No second project checkout, source
dataset, owner's Google Drive, or training cache is needed to run the model.

## First run

1. Download the complete repository with authenticated Hugging Face access while
   it is private. Prefer a commit revision from the release receipt when exact
   reproduction matters. Do not put access tokens in commands, source files,
   prompts, or logs; use the existing Hugging Face login or environment secret.
2. From this directory, use Python 3.11–3.13 and run
   `python setup_harness.py`. On minimal Ubuntu/Debian systems needing browser
   libraries, run `python setup_harness.py --with-system-deps` instead.
3. Require setup exit code 0. Read its `.harness-setup/<run>/setup.json` receipt
   and the referenced smoke/doctor results. Setup performs CPU WebGL rendering;
   it does not claim that model generation has been tested.
4. Run `python run_harness.py run --prompt-file examples/island.txt` to generate
   and render a scene. Pass `--prompt "..."` for a different task. Read the
   emitted `result.json`, raw generation, scene HTML, and three screenshots.
5. For detailed command options, use `python run_harness.py --help` and
   `python run_harness.py run --help`. The launcher automatically uses the
   repository's `.venv-harness`; activation is unnecessary.

## Commands and success criteria

| Command | Purpose | Required interpretation |
| --- | --- | --- |
| `doctor` | Check environment, package hashes, native model inventory and shard sizes | Model presence is not an inference result. Use `--verify-weights` for full shard hashes. |
| `smoke` | Render the bundled known-good scene using CPU Chromium/WebGL | Proves the local renderer executes, without loading the model. |
| `generate --prompt ...` | Generate one scene from local native weights | Check termination metadata and complete HTML extraction. |
| `render --html FILE` | Render an existing local HTML file | Check actual execution errors and screenshots. |
| `run --prompt ...` | Generate and render, optionally repair actual execution errors | A successful render establishes execution validity, not semantic/visual task satisfaction. |

Commands write a machine-readable `result.json` and return a nonzero code when
their required checks fail. Omitting `--output` creates a unique directory under
`runs/`. A provided output directory must not already exist. Preserve earlier
attempts and evidence; do not overwrite successful or failed results.

## Operating constraints

- Keep the repository private until its owner explicitly authorizes publication.
  Local setup and generation do not write to Hugging Face or Google Drive.
- Use the local full checkpoint through ordinary Transformers. Do not substitute
  an adapter, another base model, quantized weights, or a different checkpoint
  while reporting results as this release.
- Preserve the exact system prompt and chat-template handling in
  `harness/contracts.py`. Defaults are seed 3407, temperature 0.6, top-p 0.9,
  top-k 20 and thinking enabled. Output defaults to all remaining model context,
  stopping at EOS; there is no default generation time cap. Record explicit
  `--max-new-tokens` or `--max-seconds` operator limits. Complete-context
  generation can use substantial memory and time; cancellation remains available.
- Do not silently truncate input or call a token-limited/incomplete answer
  complete. Inspect the generation stop reason and HTML extraction status.
- The scene contract uses only the pinned Three.js core module. The renderer
  supplies it from `harness/assets/`; other HTTP requests and WebSocket
  connections are blocked, and service workers are disabled. Do not
  add CDN dependencies, addons, remote textures, or remote model files.
- Repairs must use observed execution feedback. `--repair-attempts` defaults to
  0 and accepts at most 3. Preserve each raw attempt and actual browser errors.
- Native CUDA extensions are not required for this consumer harness. Do not
  install Unsloth, FLA, or causal-conv1d merely to bypass a consumer setup issue.
  Scientific benchmark reproduction has a separate, stricter runtime contract.
- CPU generation requires explicit `--device cpu` and can be very slow. A GPU
  memory error is a failed attempt; do not retry indefinitely or silently switch
  precision/model identity. Reduce the requested output budget and record it.

## Troubleshooting

Use the concrete error and `QUICKSTART.md`. Missing native files usually mean a
partial download, an old adapter-only revision, or Git LFS pointers. Restore the
complete verified revision. A harness hash mismatch means local code differs
from the manifest; do not rewrite the manifest just to turn the check green.

This release retains training/export provenance. Benchmark and gradient-study
completion must be established by their own receipts; a browser smoke test or
private upload does not establish model quality or completion of those studies.
