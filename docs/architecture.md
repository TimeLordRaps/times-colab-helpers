# How the package is organized

`times-colab-helpers` turns the notebook's infrastructure and model workflow into
an importable Python package. The notebook becomes a place to choose settings,
start work, and inspect results. Implementation, tests, and reproducibility
records live in the repository.

There are three parts:

| Part | Purpose | Where it lives |
| --- | --- | --- |
| General helpers | Run processes, verify artifacts, manage owned checkpoints, and inspect hardware | `src/times_colab_helpers/` |
| RL43D release profile | Native inference, HTML rendering, MCP, GGUF, benchmarks, and the RL/RSI experiment | `src/times_colab_helpers/_profiles/rl43d_v6621/` |
| Original scientific profile | Preserve the complete earlier curation, training, benchmarking, and gradient-study workflow | `profiles/rl43d-scientific-v6619/` in the private checkout |

The public package includes the release profile and the generic
`ScientificWorkflow` adapter. The original scientific profile remains outside
the wheel and source distribution because it contains private account and
destination configuration.

## Start with the high-level workflow

```python
from times_colab_helpers import ColabWorkflow

workflow = ColabWorkflow(
    work_dir="/content/times-work",
    drive_root="/content/drive/MyDrive/RL43D_RLVR_RSI",
    profile_files={
        "release_tools/native_source_manifest.json":
            "/content/times-colab-helpers/native_source_manifest.json",
    },
)
plan = workflow.plan()
```

`plan()` describes the selected operations. `prepare()` materializes readable,
verified source files without installing dependencies or contacting cloud
services. `setup()` explicitly prepares one environment. `run_all()` performs
the requested work and writes a report as each phase progresses.

The default `run_all()` requests private source/report publication and the
registered RL/RSI pilot. GGUF conversion and original-benchmark mirroring are
explicit options. Read [migration](migration.md) for examples and the distinction
between the release workflow and the original scientific workflow.

Package import does not mount Drive, authenticate, inspect a GPU, install CUDA,
load a model, start training, or upload files. Model and browser dependencies
are loaded only by the operations that need them.

## Capability map

| What you want to do | Public API | Preserved implementation or behavior |
| --- | --- | --- |
| Run the release and RL workflow | `ColabWorkflow` | Explicit phases, logs, heartbeats, source checks, exact-result reuse, and component reports |
| Run another command with progress | `run_command` | Argument vectors without a shell, sanitized logs, explicit deadlines, and process cleanup |
| Inspect available hardware | `hardware_info` | Lightweight runtime observations without loading a model |
| Verify or copy an artifact tree | `hash_file`, `verify_manifest`, `artifacts.materialize_tree` | Streamed hashes, checked relative paths, unchanged-byte reuse, and refusal to overwrite differing sources |
| Save a complete checkpoint | `DriveCheckpointStore` | Ownership, staged copies, hashes, completion markers, retention, and recovery checks |
| Mount Google Drive in Colab | `mount_google_drive` | Explicit foreground Colab mount |
| Generate a scene | `SceneAgent.generate` or `generate_html` | Native model identity checks, remaining-context generation, and complete HTML extraction |
| Generate and render a scene | `SceneAgent.run` | Exact generated document, restricted browser execution, screenshots, and recorded errors |
| Render or diagnose existing content | `SceneAgent.render`, `smoke`, `doctor` | Pinned Three.js, browser checks, local inventory, and optional full weight verification |
| Expose the scene model to another agent | `MCPServer` | `generate_scene_html(description)` returns one HTML text block on success |
| Convert or run a GGUF model | `GGUFModel` | Pinned conversion recipe, tokenizer checks, model/projector validation, and inference |
| Collect existing benchmark evidence | `Benchmark.mirror` and `verify` | Original evidence is preserved; missing results stay pending |
| Request another LM judgment | `Benchmark.rejudge` | Explicit endpoint, judge identity, rendered-image or code mode, and retained call records |
| Run the RL/RSI experiment | `RLExperiment.run` | Verification, object checklists, frozen visual judging, policy updates, held-out comparisons, and Drive recovery |
| Inspect RL rewards without a model | `rlvr.score_result`, `group_advantages` | The registered scalar objective and explicit unknown-sample masking |
| Continue the original full experiment | `ScientificWorkflow.run` or `run_phase` | Original curation, top512 selection, full-parameter training, benchmarks, and gradient study |

The original profile also retains earlier SFT, GRPO, DPO, transport recovery,
storage maintenance, model cards, dataset publication, and diagnostic modules.
Those historical implementations remain available through its readable source
tree. They are not silently substituted for the current RL algorithm.

## General APIs and project-specific backends

The general helpers accept paths, settings, and explicit operations. They can be
used independently of RL43D. For example, the checkpoint store can persist
another project's already-written checkpoint directory on a mounted filesystem.

The release profile is deliberately specific: it identifies the model,
checkpoint, tokenizer, renderer, judge, experiment configuration, and expected
source bytes. The public adapters launch these backends in separate child
interpreters. They do not add legacy module names to the notebook's global
imports or rewrite backend source during execution.

A manifest records relative paths, byte counts, and SHA-256 digests. Verification
establishes that the files match that inventory. Use a trusted package or
repository revision as the source of the manifest; a hash alone is not proof of
who authored the files.

## Dependency environments

The installer maintains separate environments because the workloads have
different requirements:

| Environment | Used for |
| --- | --- |
| Operator | Hub access, publication, MCP utilities, and report handling |
| Native inference/rendering | Transformers model execution and Chromium rendering |
| GGUF conversion | The converter's own compatible CPU dependencies |
| RL | Native policy updates, visual judging, deterministic validators, and recovery |

The conversion environment intentionally has different Transformers and Hub
versions from native inference. Installing every pinned requirement into the
notebook interpreter would collapse that separation. Use `workflow.setup(...)`
or the documented profile installers instead.

Java, Node/Acorn, browser binaries, native kernels, and model weights are runtime
requirements for particular operations. They are not loaded by a basic import.
The relevant setup receipt records what was actually installed and checked.

## Checkpoints and publication

Large recovery checkpoints go to the configured mounted Drive destination.
The release workflow publishes source amendments and compact evidence to the
private model repository. It does not automatically promote experimental RL
weights or change repository visibility.

The generic `DriveCheckpointStore` owns one run directory. It verifies the new
checkpoint before applying its own retention policy and does not claim unrelated
directories. Its capacity check observes the mounted filesystem. A successful
write/readback is not an independent Google Drive API durability attestation,
and filesystem free space is not the same observation as account quota.

The preserved RL and historical scientific backends retain their own checkpoint
formats and recovery protocols. Packaging does not convert those checkpoints
into a new format or make them interchangeable with the generic store.

## Read results at the right level

| Observation | What it establishes |
| --- | --- |
| Package tests pass | The tested software behavior works in that test environment |
| Setup receipt is ready | The reported dependencies and setup probes passed |
| Source manifest verifies | Declared source files match their inventory |
| Model inventory verifies | The selected model files satisfy the recorded checks |
| HTML generation succeeds | Generation finished under its contract and produced a complete document |
| Rendering succeeds | The document executed under the renderer's checks |
| Benchmark is complete | The benchmark's required observations and final evidence checks passed |
| RL result is `no_learning` | The experiment reached that recorded terminal outcome; improvement is not claimed |

Inspect the complete `report` returned by an operation and its saved report path.
An outer workflow can finish its selected orchestration while an experiment
reports `no_learning` or an evidence mirror reports pending results. A missing
judgment is not converted into a score or a tie.

## Appendix: source inventory

The release profile declares **52 files**: 30 release-extension
files, 20 consumer-harness files, and their two manifests. This count includes
documentation, configuration, requirements, and the pinned Three.js asset; it
is not a claim that there are 52 Python modules. There are 30 Python files.
The public distribution includes 51 of these files. Its one private native
manifest is an explicit external input, verified against the same original
size and SHA-256 before materialization. Supplying it restores the exact
52-file runtime tree without changing the backend or experiment identity.

The private scientific profile retains **83 Python sources**: 80 active
scientific sources and three setup helpers, plus separate adapter/configuration
files. Its 43-entry historical identity registry remains distinct. See
[the scientific profile guide](scientific-workflow.md) for those boundaries.

Authoritative records:

- [Release profile inventory](../src/times_colab_helpers/_profiles/rl43d_v6621/profile.json)
- [Release extension manifest](../src/times_colab_helpers/_profiles/rl43d_v6621/source/release_tools/extension_manifest.json)
- [Consumer harness manifest](../src/times_colab_helpers/_profiles/rl43d_v6621/source/harness_manifest.json)
- [Private scientific profile inventory](../profiles/rl43d-scientific-v6619/manifest.json)
