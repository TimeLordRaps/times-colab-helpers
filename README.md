# times-colab-helpers

**Small notebooks. Reusable Python. Recoverable experiments.**

`times-colab-helpers` brings Colab setup, verified file handling, Drive checkpoints,
scene generation, rendering, MCP, GGUF, benchmarks, and RL experiment orchestration
behind ordinary Python imports. Notebook cells contain settings and calls;
implementation lives in versioned, readable source files.

```python
from times_colab_helpers import ColabWorkflow

workflow = ColabWorkflow(
    work_dir="/content/RL43D_Release_Additions",
    drive_root="/content/drive/MyDrive/RL43D_RLVR_RSI",
    profile_files={
        "release_tools/native_source_manifest.json":
            "/content/times-colab-helpers/native_source_manifest.json",
    },
)
result = workflow.run_all()
print(result.status, result.report_path)
```

The owner Colab supplies the native manifest automatically. For a separate
installation, pass your verified manifest through `profile_files` as shown
above; private Drive destinations are never included in the public package.

The included RL43D profile continues the existing checkpoint and registered
RL/RSI experiment. Full recovery checkpoints stay on mounted Google Drive.
Source and compact reports go to the same private Hugging Face model repository.
The original scientific pipeline is a separate, explicit compatibility workflow.

## Installation

**Version 0.1.1 is prepared for PyPI; it has not been published there by this
repository extraction.** Install the delivered wheel in a fresh Colab:

```python
%pip install /path/to/times_colab_helpers-0.1.1-py3-none-any.whl
```

For development, clone this repository using your existing GitHub access:

```bash
git clone https://github.com/TimeLordRaps/times-colab-helpers.git
cd times-colab-helpers
python -m pip install -e '.[dev]'
```

After an owner publishes the first PyPI release, the install becomes:

```python
%pip install times-colab-helpers==0.1.1
```

Python 3.11+ is required. The base package has **no third-party dependencies**.
Importing it does not install packages, mount Drive, authenticate, start a model,
train, or upload anything. Heavy backends use explicit setup calls and their own
isolated environments. The full-parameter RL43D pilot needs the larger GPU runtime
described in its profile; ordinary helpers and offline diagnostics run on CPU.

## Start with the task you need

| Task | Python interface |
| --- | --- |
| Run the release and RL/RSI workflow | `ColabWorkflow.run_all()` |
| Preview actions without running them | `ColabWorkflow.plan()` |
| Prepare one environment | `ColabWorkflow.setup()` or `Environment` |
| Inspect hardware | `hardware_info()` |
| Run a process with logs and cancellation | `run_command()` |
| Hash, verify, and materialize files | `artifacts` |
| Commit and retain recovery checkpoints | `DriveCheckpointStore` |
| Generate and render native scene HTML | `SceneAgent` |
| Expose the agent through stdio MCP | `MCPServer` / `times-colab-mcp` |
| Convert, inspect, and run GGUF | `GGUFModel` |
| Mirror evidence or explicitly rejudge it | `Benchmark` |
| Run verified-HTML RL with frozen visual judging | `RLExperiment` |
| Replay the historical scientific pipeline | `ScientificWorkflow` with the private replay profile |

## Colab: prepare, run, inspect

Store your Hugging Face access token in the Colab secret named `HF_TOKEN`. The
workflow also accepts an existing Hub login or `HF_TOKEN` environment variable.
It uses a hidden prompt only if no credential is available during an explicit run.

```python
from times_colab_helpers import ColabWorkflow

workflow = ColabWorkflow(
    work_dir="/content/RL43D_Release_Additions",
    drive_root="/content/drive/MyDrive/RL43D_RLVR_RSI",
    profile_files={
        "release_tools/native_source_manifest.json":
            "/content/times-colab-helpers/native_source_manifest.json",
    },
)
workflow.plan()  # No network, installation, GPU probe, or training.
result = workflow.run_all()
```

Run all installs/verifies the operator environment, verifies private access,
publishes the source amendment, and checks for an exact completed experiment.
If that experiment is already terminal, it reuses the verified report before
GPU setup or model downloads. Otherwise it checks the GPU and mounted Drive,
prepares the native RL environment and exact model inputs, resumes/trains,
evaluates, and publishes the compact report. A `no_learning` result stays
`no_learning`; successful orchestration does not mean the model improved.

Select independent operations explicitly:

```python
workflow.run_all(rl=False)                # Source release only.
workflow.run_all(rl=False, gguf=True)     # Also export/verify GGUF.
workflow.run_all(publish=False)          # Experiment without Hub writes.
workflow.setup("native")                 # Consumer inference and rendering.
workflow.setup("rl", torch_backend="cpu") # CPU dependency/tool checks, not a GPU training claim.
```

The original benchmark mirror requires its original Drive folder explicitly:

```python
workflow.run_all(
    rl=False,
    mirror_benchmarks=True,
    campaign_folder_id="YOUR_ORIGINAL_CAMPAIGN_FOLDER_ID",
)
```

Mirroring preserves existing observations. It does not create missing benchmark
generations or claim that an unfinished comparison is complete.

## Generate HTML or expose an MCP tool

Use verified local model weights and an explicitly prepared native environment:

```python
from times_colab_helpers import SceneAgent

agent = SceneAgent(
    package_root="/path/to/prepared/profile",
    model_dir="/path/to/verified/native/model",
)
result = agent.run("Create a Three.js scene with three red cubes on a white floor.")
html = result.html
```

Generation defaults to EOS or the remaining verified model context. There is no
default 8,192-token output cap and no default generation timer. You can supply
explicit `max_new_tokens` or `max_seconds` budgets; a truncated attempt is never
returned as successful HTML.

```python
server = workflow.mcp(validate_render=True)
server.client_config()  # Paste this configuration into your MCP client.
# server.serve()        # Explicitly start the stdio server.
```

The MCP tool is `generate_scene_html(description)`. A successful response contains
one HTML text block. Native/GGUF selection and local paths belong in the server
configuration. Errors remain MCP errors; the tool does not expose shell commands,
arbitrary endpoints, or credentials. Stdio is reserved for the protocol.

## Reusable checkpoint storage

```python
from times_colab_helpers import DriveCheckpointStore, mount_google_drive

mount_google_drive()
store = DriveCheckpointStore(
    "/content/drive/MyDrive/my-experiment", run_id="experiment-001", keep=2
)
checkpoint = store.commit_directory("/content/checkpoint-ready", step=100)
recovered = store.latest()
```

Each checkpoint is copied, hashed, read back, and marked complete before the
latest pointer changes or retention runs. Cleanup stays inside the store's
marked run directory. Unrelated and corrupt directories are retained for
inspection. Mounted-filesystem readback is reported as such; it is not an
independent Google Drive service durability or quota attestation.

## What is preserved

The packaged RL43D backend retains HTML/JavaScript verification, isolated browser
rendering, prompt object checklists, frozen MiMo visual judging and calibration,
group-relative policy updates, unknown masking, held-out base/start/final
evaluation, finite capacity recovery, and at most two complete Drive checkpoints.
Its scientific objective and native checkpoint identities remain explicit.

The functionality of the original 83-module scientific workflow remains in the private
`profiles/rl43d-scientific-v6619/` directory. Eighty-one module files are unchanged;
two explicitly amended modules now load 20 ordinary consumer files instead of
an encoded source payload. Consumer bytes and the campaign identity are verified
unchanged. The private profile is excluded from both public
distribution formats because it contains historical private account settings.
The generic `ScientificWorkflow` adapter is included. See
[the migration map](docs/migration.md) for every retained capability.

The model release can still contain its complete consumer harness in one Hugging
Face repository. This development repository does not become a second checkout
requirement for people consuming that self-contained model release.

## Documentation

- [API guide](docs/api.md)
- [Architecture](docs/architecture.md)
- [Migration and compatibility](docs/migration.md)
- [Historical scientific workflow](docs/scientific-workflow.md)
- [Publishing to PyPI](docs/publishing.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Contribution guide](CONTRIBUTING.md)

## Development and verification

```bash
python -m pip install -e '.[dev]'
python -m pytest
ruff check src tests scripts
ruff format --check src tests scripts
python -m build
python -m twine check dist/*
python scripts/check_distribution.py dist/*
```

CI checks supported Python versions on Linux and core/package behavior on Windows.
Local CPU tests establish package behavior, source integrity, process cleanup and
recovery semantics. They do not establish live GPU training, model quality, new
benchmark scores, or remote publication success. See the committed validation
receipt for what was actually executed during this extraction.

## License

The new helper library is MIT licensed. Existing notices for the consumer harness
and bundled Three.js are retained. Model weights are not distributed by this
package and keep their own upstream licenses. Private historical replay sources
remain outside public distributions.
