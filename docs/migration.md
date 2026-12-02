# Move from embedded notebook source to imports

The package moves implementation out of notebook cells and into versioned Python
modules. Your fresh Colab needs installation, a small configuration block, and
an explicit operation. Existing model, checkpoint, and experiment identities
remain attached to their recorded evidence.

Follow the repository [installation instructions](../README.md) for the
available wheel or repository revision. A prepared PyPI publishing workflow
does not mean that the project has already been uploaded to PyPI.

## The short Colab entry point

After installing the package:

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
result = workflow.run_all()
print(result.report_path)
```

This requests the release profile's private source/report publication and
registered RL/RSI pilot. It uses the configured Drive directory for recovery
state. It does not invoke the older complete scientific campaign.

To inspect the selected work first, call `workflow.plan()`. To prepare source
without installing dependencies or starting cloud operations, call
`workflow.prepare()`.

## Common changes

| Previous notebook operation | Package equivalent |
| --- | --- |
| Run dozens of source-writing cells | Install the package, then `workflow.prepare()` or `run_all()` |
| Run the release/RL orchestration cell | `workflow.run_all()` |
| Prepare a native consumer environment | `workflow.setup("native")` |
| Generate HTML from a local native model | `workflow.agent(model_dir=...).generate_html(prompt)` |
| Generate and inspect browser output | `workflow.agent(model_dir=...).run(prompt)` |
| Produce MCP client configuration | `workflow.mcp(model_dir=...).client_config()` |
| Export the declared GGUF recipe | `workflow.run_all(rl=False, gguf=True)` or `GGUFModel.export(...)` |
| Read the original benchmark evidence from Drive | `workflow.run_all(rl=False, mirror_benchmarks=True, campaign_folder_id=...)` |
| Rejudge retained benchmark evidence | `workflow.benchmarks().rejudge(...)` |
| Resume only the configured RL experiment | `workflow.rl_experiment().run(...)` with already-prepared input paths |
| Continue original curation/training/gradient study | `ScientificWorkflow` with the private scientific profile |

The low-level adapters require their model files and runtime environments to be
prepared. They make those dependencies explicit; creating an adapter is not an
implicit model download.

## Select the work you want

Release additions without running the RL pilot:

```python
result = workflow.run_all(rl=False)
```

Run the RL pilot while suppressing source and report writes to Hugging Face:

```python
result = workflow.run_all(publish=False)
```

Private model reads can still require authentication in that case. Recovery
checkpoints continue to use Drive.

Request GGUF conversion explicitly:

```python
result = workflow.run_all(rl=False, gguf=True)
```

Only request an original benchmark mirror when you have the correct campaign
folder ID:

```python
result = workflow.run_all(
    rl=False,
    mirror_benchmarks=True,
    campaign_folder_id="YOUR_AUTHORIZED_CAMPAIGN_FOLDER_ID",
)
```

Mirroring gathers existing evidence. It does not generate missing base/candidate
samples. The original scientific workflow and the RL pilot each have their own
generation and evaluation procedures.

## Native inference and MCP

After the native environment and model files are prepared:

```python
agent = workflow.agent(model_dir="/content/verified-native-model")
html = agent.generate_html("A small island with three red towers and a stone bridge.")

server = workflow.mcp(
    model_dir="/content/verified-native-model",
    validate_render=True,
)
client_configuration = server.client_config()
```

MCP callers use `generate_scene_html(description)`. A successful tool response
contains one HTML text block. Check the MCP error flag; failed or truncated
results are not successful documents. Model paths and backend settings stay in
the server configuration.

Native and MCP generation use the remaining verified context by default. There
is no implicit 8192-token output limit or default generation time cap. If you
supply `max_new_tokens` or `max_seconds`, that explicit budget is recorded.
Model loading has a separate timeout. The RL pilot also has its own explicit
experimental budgets; changing the MCP defaults does not remove those budgets.

## Reuse and storage

Use the same `work_dir` to reuse verified local source packages, environments,
and downloaded model files. Use the same `drive_root` to find the experiment's
recovery state. A changed source or configuration can produce a different
experiment identity, so selecting the same directory alone does not authorize
reusing an incompatible checkpoint.

The workflow checks an existing exact terminal report before repeating expensive
RL setup and model downloads. A `no_learning` result remains distinct from a
successful improvement. Failed, unknown, or incomplete observations retain their
actual status rather than being relabeled as complete.

For unrelated projects, `DriveCheckpointStore` provides a general owned-directory
checkpoint API. Existing RL43D recovery files keep their original format and
their original verifier; there is no automatic checkpoint-format migration.

Installing the package does not hot-patch an already-running notebook process.
Use the new entry point for a subsequent invocation. The original source
notebooks remain useful provenance records and should not be rerun merely to
change release packaging.

## One model repository remains sufficient for consumers

GitHub is the development and package-release home. The private Hugging Face
model repository remains the consumer distribution for the model, its harness,
MCP tool, GGUF artifacts, and published evidence. A model consumer can continue
using those co-located files without checking out the development repository or
obtaining the owner's private training profile.

This extraction does not publish model weights, switch the model to public, or
promote RL checkpoints. Those are separate actions with their own evidence and
release decisions.

## Appendix: the recorded portability amendment

One bundled release-backend change makes original-benchmark collection portable:
the Drive campaign folder is read from the explicit runtime environment variable
`RL43D_CAMPAIGN_DRIVE_FOLDER_ID`. The high-level API supplies it from
`campaign_folder_id`; the old private folder is no longer an embedded default in
the bundled benchmark mirror.

The extension manifest records this amendment and its parent manifest. It does
not change the RL objective, registered RL source files, default RL
configuration, consumer harness manifest, native checkpoint, or frozen judge.
Recomputing the actual backend's default experiment identity yields:

```text
78286207136faa08434f8adcdb169c8687f4f0fe3196b0204681553cd84f285f
```

The private historical profile has a separate source-preservation contract. Its
81 original Python files remain byte-identical; two consumer-transport modules carry an explicit, verified amendment and its real offline resolvers
reproduce the original ranked campaign. See
[Scientific workflow](scientific-workflow.md).
