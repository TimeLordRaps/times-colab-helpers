# Workflows, storage and integrations

## Explicit notebook steps

```python
from times_colab_helpers import ColabWorkflow

workflow = ColabWorkflow("./experiment")
workflow.add(
    "prepare",
    lambda context: {"ready": True},
    revision="prepare-v1",
    inputs={"dataset_revision": "dataset-v1"},
    validate=lambda result: result.get("ready") is True,
)
print(workflow.plan())
result = workflow.run_all()
```

Construction and planning do no work. `run_all` executes only registered actions.
Supply a meaningful artifact validator for steps that should resume. A hash or
file-inventory check is appropriate for produced files; a Boolean-only validator
like the minimal example cannot verify an external artifact. A step without a
validator runs again. Cache identity includes the step revision, inputs and all
preceding step identities/results. Change the revision when action behavior
changes. Results and status are written only in the supplied directory.

The workflow stops on an exception, records its type and status, and propagates
it. It does not keep retrying a failing stage or infer that a finished process
produced a valid model. An OS-backed exclusive lock prevents simultaneous writers.

## Checkpoint storage

```python
from times_colab_helpers import DriveCheckpointStore, mount_google_drive

mount_google_drive()  # Explicit Colab authorization/mount action.
store = DriveCheckpointStore(
    "/content/drive/MyDrive/my-experiment",
    run_id="run-001",
    keep=2,
)
checkpoint = store.commit_directory("/content/completed-checkpoint", step=100)
latest = store.latest()
```

The same store works with an ordinary local directory. It owns a marked run
directory, verifies a copied checkpoint before moving the latest pointer, and
retains at least the current and previous complete checkpoints. It preserves
unrelated or corrupt directories for inspection. A mounted-filesystem readback
does not independently attest Google Drive account quota or service durability.
Model and optimizer serialization belong to the caller or training backend.

Pass `checkpoint_store=store` to the built-in training adapters to copy complete
saved Trainer checkpoints. Resume from a verified checkpoint's `.path`.

## HTML generation and MCP

```python
from times_colab_helpers import SceneAgent, MCPServer

agent = SceneAgent(client, verify=your_browser_and_format_verifier)
result = agent.generate("Create a scene with three red cubes on a white floor.")
html = result.html
server = MCPServer(agent)
# server.serve()  # Explicitly start a stdio MCP server.
```

The model client is configured as in the judging guide. The optional verifier
receives HTML and must return a mapping with `passed=True` to accept it; it can
include `render_verified=True` after actually checking a render. Without that
callback, only the complete-document envelope is checked, and render status
remains unverified. The wrapper does not infer browser success from valid text.

The MCP tool exposes only `generate_scene_html(description)`. Success is one
HTML text block, with no exposed thought trace or added token cap. Generation or
verification failure is an MCP error. No shell, model-path, credential or arbitrary
endpoint argument is exposed to the calling agent. Your server script supplies
those settings. Install the `mcp` extra only when serving MCP.

## GGUF tools

```python
from times_colab_helpers import GGUFModel, run_command

gguf = GGUFModel("./export/model-f16.gguf", llama_cpp_dir="./llama.cpp")
# gguf.convert_hf("./trained-model", outtype="f16")
# gguf.quantize("./export/model-Q4_K_M.gguf", quantization="Q4_K_M")
# command = gguf.server_command(context_size=32768, parallel=4)
# run_command(command)  # Explicit long-running server.
```

Provide your own installed llama.cpp tools and supported model. Conversion and
quantization refuse existing output paths and verify that the tool produced a
nonempty artifact. They do not certify quantization quality or architecture
support. Server context/parallel settings are explicit; omitted values use the
selected server/model's settings. No binaries or weights are downloaded by these
adapters. See the upstream [conversion/quantization documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize).

## External source profiles

`Profile.from_directory(path)` verifies a caller-supplied `profile.json` and its
ordinary `source/` files. `with_external_files` binds required external files by
their exact declared size/hash; `materialize` copies and rechecks the inventory.
The public library includes no built-in account or model profile.

`ScientificWorkflow(profile_dir, work_dir)` supports an externally maintained
driver with a complete manifest. Such profiles are executable Python you choose
to trust. File hashes establish byte consistency, not independent author trust
or a sandbox. Keep private profile configuration outside public source control.
