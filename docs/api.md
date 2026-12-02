# API guide

The distribution is named `times-colab-helpers`; Python imports use
`times_colab_helpers`. The base package depends only on the standard library.
Heavy models and services are loaded only during explicit operations.

## Workflow and profiles

`ColabWorkflow(work_dir=None, *, drive_root=None, profile="rl43d-v6621",
profile_files=None, python=None, progress=None)` owns one working directory. `plan()` is read-only,
`prepare()` materializes exact source, and `setup(mode)` explicitly prepares one
environment. Modes are `operator`, `native`, `render`, `conversion`, and `rl`.
Consumer setup verifies dependencies and actual CPU rendering independently of
the separate model-weight directory. It does not claim model inference passed.

`run_all(rl=True, publish=True, gguf=False, mirror_benchmarks=False,
campaign_folder_id=None, with_system_deps=True, token=None)` returns a
`WorkflowResult` containing `status`, `report_path`, and the complete structured
report. Failed/cancelled phases save their reports and raise. Use `rl=False` for
release-only work. `publish=False` suppresses Hub mutations.

`Profile.bundled()` loads the included profile. `Profile.from_directory(path)`
loads a trusted custom profile with `profile.json` and a `source/` tree.
`verify()` checks declared byte inventories; `materialize(path)` copies matching
ordinary files without overwriting changed code. `describe()` reports its
identity, counts and model reference. A hash verifies consistency, not author trust.

The public bundle contains 51 backend files. Its private native source manifest
is declared as an external input with its original size and SHA-256. Bind it
with `Profile.bundled().with_external_files({"release_tools/native_source_manifest.json": path})`
or pass that mapping as `ColabWorkflow(profile_files=...)`.
`missing_external_files` lists unbound inputs. `verify()` reports only bytes
actually verified; `materialize()` requires the complete inventory, allowing
reuse of an already verified matching file in an existing destination. The
owner Colab supplies the external file automatically. CLI commands accept
`--native-manifest /path/to/native_source_manifest.json`.

## Runtime and environments

```python
from times_colab_helpers import Environment, hardware_info, run_command

info = hardware_info("/content", include_gpu=True)
result = run_command(["python", "-c", "print('ready')"], timeout=30)
env = Environment("/content/my-isolated-env").create()
env.install(["some-package==1.0.0"])
env.check()
```

The package never runs shell strings through a shell. `run_command` accepts an
argument vector, optional `cwd`, environment overrides, explicit timeout, unique
log path and progress callback. `None` environment values remove inherited
variables. It cleans up its owned process group on cancellation and timeout.
Errors expose the sanitized `CommandResult` through `CommandError.result`.

`Environment` creates an isolated environment without depending on `ensurepip`.
It verifies interpreter ownership, seeds pip through the host's `--python`
support, and checks dependency consistency. Environment setup is explicit,
bounded and resumable; imports never perform it.

## Artifacts and checkpoint storage

`artifacts.hash_file`, `canonical_json`, `atomic_write_json`, `build_manifest`,
`verify_manifest`, and `materialize_tree` provide ordinary-file integrity checks.
Unsafe paths and symlink escapes are rejected. A declared source mismatch is an
error; verification never silently rewrites the manifest.

`DriveCheckpointStore(root, run_id, keep=2)` manages one marked experiment.
`commit_directory(source, step=...)` copies and verifies a complete checkpoint,
then commits its pointer and applies retention. `latest()` re-verifies recovery
bytes. `save_json()` writes a run-scoped report. `capacity()` reports observed
filesystem capacity separately from unknown remote account quota.

## Scenes, HTML and MCP

`SceneAgent(package_root, model_dir=None, python=None, device="auto")` provides
`doctor`, `smoke`, `generate`, `generate_html`, `render`, and `run`. Generation
accepts `prompt` or `prompt_file`; sampling and explicit output/time budgets are
recorded. `run` allows 0–3 repair attempts based on observed execution errors.

`RunResult` includes `output_dir`, `report_path`, `report`, `status`, `success`,
and `html`. Accessing `html` requires a successful complete artifact. It does not
convert failed/truncated output into a successful response.

`html.extract_complete_html` handles final-answer boundaries without stripping
literal strings from the final document. `remaining_generation_budget` derives
an optional bound from actual model context and prompt length.

`MCPServer` configures native/GGUF backends, worker interpreter, optional budgets,
context size, and rendering validation. `client_config()` returns a client-ready
stdio configuration. `serve()` inherits stdio directly so log banners cannot
corrupt the protocol. Successful `generate_scene_html` calls return HTML only.

## GGUF and benchmarks

`GGUFModel.export(native_dir, output, ...)` uses the existing pinned conversion
recipe and separate CPU converter. `generate` and `run` consume an explicit
verified GGUF manifest and canonical tokenizer assets. Conversion, smoke
verification and measured quality remain separate outcomes.

`Benchmark.mirror(output, source_output=...)` collects original local evidence;
`campaign_folder_id=...` explicitly selects authenticated Drive collection.
With no source, it records a pending status. `verify(bundle)` checks an existing
bundle. `rejudge(bundle, output, endpoint=..., judge_model=..., mode=...)` is the
explicit LM call operation. `mode="vision"` uses actual rendered captures;
`mode="code"` measures static implementation instead. Unknown calls stay unknown.

## RL/RSI and historical science

`RLExperiment(package_root, python=...)` runs the declared verifier/judge/training
pipeline against prepared native/base directories and a Drive recovery root.
`score_result` and `group_advantages` expose the registered scalar objective and
unknown masking for inspection. They are not evidence that a model improved.

The included experiment preserves deterministic syntax/execution gates, itemized
visual inclusion requirements, calibration, frozen MiMo judging, thought-length
shaping, code-span consistency proxy, actual policy updates and held-out
base/start/final evaluation. See the profile's `release_tools/RLVR_RSI.md` for its
exact scientific and operational limits.

`ScientificWorkflow` operates the separately retained private replay profile.
It exposes the original full training/curation/benchmark/gradient-study pipeline
without importing legacy modules into the notebook kernel. Its setup and
authentication contract is documented in [Scientific workflow](scientific-workflow.md).
