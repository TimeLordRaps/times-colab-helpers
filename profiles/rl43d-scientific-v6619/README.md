# Original RL43D scientific workflow

This **private compatibility profile** preserves the complete original V6.6.19
scientific workflow: source curation, saved-score top512 selection, full-parameter
training, Drive recovery, export, original benchmarks, and gradient-order study.
It retains the functionality of 83 Python modules. Eighty belong to the scientific source
registry; three are independently hashed setup helpers. The old campaign's
43-entry registry remains separate.

The consumer-harness transport is now ordinary readable files under
`source/consumer_harness_v1/`. An explicit amendment replaces the former
encoded payload table with a small filesystem loader and updates the execution
allowlist/provenance module. The other 81 module files remain byte-identical.
All 20 consumer outputs and their original manifest remain byte-identical.
`config.json` keeps the original source registry separately from the current
executed hashes; `amendments/readable_consumer_assets_v1.json` records both
changed modules and the exact resource inventory. The original encoded module
is not included in this Git repository or its new source archive.

This directory is intentionally **excluded from the public wheel and source
distribution**. It contains owner-specific private repository, Google account,
and Drive destination identifiers. Obtain it from the owner's authorized private
checkout. Do not copy it into a public release by broadening package discovery.
The generic `ScientificWorkflow` adapter is included in the Python package.

## Inspect and verify without starting the workflow

```python
from times_colab_helpers.scientific import ScientificWorkflow

science = ScientificWorkflow(
    "/content/times-colab-helpers/profiles/rl43d-scientific-v6619",
    "/content/rl43d-scientific",
)
profile = science.prepare()
configuration = science.configure(hardware={
    "gpu": "configuration fixture",
    "memory_GiB": 95.0,
    "bf16_supported": True,
})
assert configuration["configuration_verified"]
assert not configuration["live_hardware_verified"]
print(configuration["bundle"]["config"]["campaign_hash"])
```

The expected campaign is
`48b8a6630f42a328d5c50003d988c971651e4662cb4791e5f6d35b026ef953f6`.
The hardware dictionary above is only a configuration fixture. It does not prove
that a GPU exists or can train the model. Construction and `prepare()` do not
start subprocesses, authenticate, install dependencies, or load a model.
`configure()` runs the original resolvers in a separate interpreter using only
standard-library dependencies. It writes a local invocation record.

## Prepare a real execution environment

The historical workflow requires Linux/Colab, a CUDA GPU with at least 70 GiB,
BF16 support, its exact pinned Python dependencies, and the original native
kernel and Chromium checks. This profile does **not** pretend that acknowledging
setup installs or validates the complete GPU environment.

1. Select the compatible GPU runtime. Install `requirements-runtime.txt`
   explicitly into the interpreter passed as `python=`; use that runtime's
   compatible Torch/torchvision builds. The original requirements include
   Unsloth installation tooling, although fresh native training workers do not
   load an Unsloth model or train a PEFT adapter.
2. Run the original setup helpers below. They perform real installations and
   probes, so use them in the intended Colab runtime, not on package import.
3. Read `HF_TOKEN` from Colab secrets into the notebook environment and complete
   Google authorization in the foreground notebook. The child workflow never
   starts an interactive token or OAuth prompt.

```python
import os
import sys
from google.colab import auth, userdata
from times_colab_helpers.runtime import run_command

profile = science.prepare()
source = profile / "source"
setup = science.work_dir / "setup"
setup.mkdir(parents=True, exist_ok=True)

# Authentication remains in this foreground notebook.
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
auth.authenticate_user(clear_output=False)

run_command([
    sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed",
    "-r", str(profile / "requirements-runtime.txt"),
], timeout=3600)
run_command([
    sys.executable, "-B", str(source / "v6_browser_setup.py"),
    "--source-dir", str(source), "--output-dir", str(setup / "browser"),
    "--browser-root", str(science.work_dir / "runtime_browser"),
], timeout=900)
import json
browser = json.loads((setup / "browser/browser_setup_status.json").read_text())
assert browser["verified"] is True
os.environ["PLAYWRIGHT_BROWSERS_PATH"] = browser["browser_path"]
run_command([
    sys.executable, "-B", str(source / "native_kernel_recovery.py"),
    "--cache", str(science.work_dir / "runtime_native_wheels"),
    "--logs", str(setup / "native_recovery"),
], timeout=4200)
run_command([
    sys.executable, "-B", str(source / "v5_native_kernels.py"),
    "--output", str(setup / "native_kernel_preflight.json"),
], cwd=source, env={"PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1"}, timeout=900)
```

If `ScientificWorkflow(..., python=...)` selects a different interpreter, use
that same executable for these setup commands. No installer is run by the
constructor or `configure()`. Each installer must finish successfully; inspect
its receipts. Acknowledging setup does not bypass the original runtime checks.

## Continue the full workflow

```python
result = science.run(setup_acknowledged=True)
```

This call probes the actual GPU, checks installed versions, loads already
authorized Google credentials, and then invokes `v6_workflow.run()`. It can
generate, grade, train, publish, and retire the original workflow's narrowly
owned superseded checkpoints. Existing Drive checkpoints and immutable evidence
are verified and reused through the original implementation. It does not launch
the newer RL/RSI pilot; that has a separate package API.

`resume=True` is the only supported setting for this fixed historical campaign.
There is no implicit total timeout. Pass `timeout=` only when an intentional
outer process limit is wanted; interrupted work remains incomplete until the
original reconciliation rules verify it.

For a deliberate individual phase with its dependencies already present:

```python
phase = science.run_phase("benchmark_candidate", setup_acknowledged=True)
assert phase["whole_experiment_verified"] is False
```

The complete list of 31 phases is in `config.json`. Only `run()` executes their
declared order and the final whole-experiment verification. A completed single
phase is not a completed benchmark or release.

## Source and migration evidence

`config.json` records the source notebook SHA-256, exact 80 active-source hashes,
43 legacy hashes, three setup hashes, original defaults, operational overrides,
and expected ranked campaign. The configuration was extracted with Python AST
literal evaluation. No notebook cell was executed to create it.

`driver.py` is new, separately inventoried orchestration. It calls the original
resolvers and worker controller, verifies the explicit transport amendment,
and checks the unchanged campaign identity. The legacy, registered and ranked
scientific identity registries remain unchanged; amended executed source hashes
are recorded separately. The adapter runs children with an explicit
working directory and `PYTHONPATH`, without modifying the parent process's
import path or installing global module aliases.

On Linux, cancellation also terminates the adapter's observed descendant
processes, including historical workers that create separate process sessions.
PID start times are checked before signaling to avoid acting on reused PIDs.

The adapter's transport is different from the original notebook: it requires
explicit existing setup and foreground authentication, and does not repeat the
notebook's preliminary private-model mirror or its Colab credit-release watchdog.
Those original implementations remain in the preserved source tree. Use the
main release API for consumer-model publication. The scientific workflow retains
its own exact evidence and final verification requirements.

All source is ordinary readable UTF-8. No source archive, base64 payload, or
compressed bootstrap is executed. Model weights are not included. Existing
consumer-harness and third-party license notices retain their original scope;
this compatibility inventory does not change any upstream model license.
