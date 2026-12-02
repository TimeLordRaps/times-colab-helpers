# Continue the original scientific workflow

The package preserves the earlier full experiment through `ScientificWorkflow`.
Use it when you need original curation, full-parameter training, the original
benchmarks, or the gradient-order study. The newer release/RL entry point is
`ColabWorkflow`; it does not silently start this larger experiment.

The original profile is available in the **private repository checkout** at
`profiles/rl43d-scientific-v6619/`. It is excluded from the public wheel and source
distribution because its exact historical sources contain owner-specific
account and destination configuration. The adapter itself is part of the
installable package.

## Check the profile without starting training

```python
from times_colab_helpers import ScientificWorkflow

science = ScientificWorkflow(
    profile_dir="/content/times-colab-helpers/profiles/rl43d-scientific-v6619",
    work_dir="/content/rl43d-scientific",
)
profile_directory = science.prepare()
```

Construction performs no filesystem or cloud work. `prepare()` verifies the
profile and copies ordinary readable files to a directory identified by its
manifest hash. Identical files are reused; differing existing files cause an
integrity error instead of being overwritten.

You can then run the original configuration resolvers offline:

```python
configuration = science.configure(hardware={
    "gpu": "offline configuration fixture",
    "memory_GiB": 95.0,
    "bf16_supported": True,
})
assert configuration["configuration_verified"] is True
assert configuration["live_hardware_verified"] is False
assert configuration["workflow_started"] is False
```

That fixture checks configuration provenance. It does not establish that your
runtime has a suitable GPU. Actual execution performs a real hardware probe.

## Prepare the real runtime

The historical workflow needs Linux/Colab, a BF16-capable CUDA GPU with at least
70 GiB, its pinned Python dependencies, the original native-kernel checks, and
the pinned browser setup. It also needs an authorized Hugging Face token and
Google credentials for its existing private destinations.

Follow the [private profile's setup instructions](../profiles/rl43d-scientific-v6619/README.md).
They include the exact requirements file, original browser and native-kernel
setup commands, and foreground Colab authentication. Read the generated setup
receipts before continuing.

If you use an isolated Python environment, pass its executable when constructing
the adapter:

```python
science = ScientificWorkflow(
    "/content/times-colab-helpers/profiles/rl43d-scientific-v6619",
    "/content/rl43d-scientific",
    python="/content/scientific-env/bin/python",
)
```

Use that same interpreter for setup. Acknowledging setup does not install
dependencies, authenticate, or bypass the original runtime checks. The child
process uses credentials that were already authorized in the foreground; it
does not open an interactive OAuth or token prompt.

## Resume the full experiment

```python
result = science.run(setup_acknowledged=True)
```

This explicit call can generate, grade, train, publish, and apply the original
workflow's narrowly scoped checkpoint retention. It preserves the existing
campaign and Drive destination. It reuses completed work only when the original
evidence checks admit it.

The fixed profile supports verified continuation: `resume=True` is the only
supported mode. It does not silently create a new campaign or discard an old
one. There is no default overall timeout. An explicit `timeout=` stops the
adapter's owned work and leaves completion to the original recovery checks.

The 31 declared phases cover:

| Phase group | Work retained |
| --- | --- |
| Preflight | Storage planning, native hardware smoke, and frozen source verification |
| Data | Existing evidence import, strict curation or saved-score top512 selection, and dataset publication |
| Training | Full-parameter updates, checkpoint recovery, export, and initial publication |
| Benchmarks | Frozen protocols and rubrics, base/candidate generation, execution checks, visual judgments, aggregation, and publication |
| Core verification | Evidence/card verification and eligible local training-cache release |
| Gradient study | Preregistration, probes, audit generations and judgments, order search, training arms, confirmation, reports, and publication |

After those phases, the original whole-experiment verifier checks the release
and required gradient-study evidence. A destination URL or individual checkpoint
does not replace that final result.

## Run one deliberate phase

When its dependencies already exist in the verified campaign store:

```python
phase = science.run_phase(
    "benchmark_candidate",
    setup_acknowledged=True,
)
assert phase["whole_experiment_verified"] is False
```

The phase uses the original durable controller and transport reconciliation.
Missing prerequisite evidence produces an error; the adapter does not invent a
preceding completion marker. Use `run()` to execute the complete declared order.

The original implementations of storage authorization, selective recovery,
earlier SFT/GRPO/DPO, private model mirroring, card generation, and diagnostics
remain in the profile's source tree. The adapter does not automatically repeat
the notebook's preliminary private-model mirror or Colab credit-release
watchdog. The main release API handles consumer publication.

## What the extraction verifies

The profile retains the functionality of all 83 original Python modules. An
explicit source-representation amendment replaces one encoded consumer payload
module with a readable filesystem loader and updates the execution allowlist
and provenance module. The other 81 module files remain byte-identical. All
20 consumer output files and their original manifest remain byte-identical;
they now live as ordinary files in `source/consumer_harness_v1/`.

The original source registry is retained as `original_source_hashes`; the
executed registry records the two amended hashes. The legacy, registered, and
ranked scientific identity registries themselves remain unchanged. The amendment
record includes the before/after module hashes and complete consumer inventory.

Its configuration was
extracted from the source notebook using AST literal evaluation; notebook cells
were not executed during extraction. The new `driver.py` is separately recorded
orchestration around the original modules.

The package tests exercise the real original configuration resolvers in a fresh
child process and verify the unchanged campaign identity. They also check source
tampering, inert construction, parent import isolation, setup acknowledgement,
and cancellation of a child that starts its own process session.

Those are software and provenance checks. Packaging and these CPU tests do not
establish a new completed GPU training run, model-quality improvement, model
publication, or completed benchmark.

## Appendix: identities and source counts

| Record | Meaning |
| --- | --- |
| 80 active-source hashes | Exact scientific execution inventory passed to the original workflow |
| 43 legacy hashes | Earlier campaign identity retained by its resolver |
| 3 setup helpers | Native-kernel recovery, browser setup, and runtime guard, outside the scientific registry |
| 83 scientific/setup modules | 81 byte-identical files plus two explicitly amended consumer-transport modules |
| 20 readable consumer resources | Exact original consumer code, documentation and assets, unpacked into ordinary files |
| Original/current source registries | Historical identities and currently executed bytes recorded separately |
| `driver.py` | New structured orchestration, separately inventoried |

The adapter passes the explicit 80-entry inventory. It does not use a directory
glob that would incorrectly merge the three setup-only files into the
scientific registry.

Expected ranked campaign:

```text
48b8a6630f42a328d5c50003d988c971651e4662cb4791e5f6d35b026ef953f6
```

Original V6.6.19 notebook SHA-256:

```text
fae1bbdbb3fa8e0348c3a170b203e5633459a1853d45c6ebb5ff08799d7538ff
```

See the [profile configuration](../profiles/rl43d-scientific-v6619/config.json)
and [file manifest](../profiles/rl43d-scientific-v6619/manifest.json) for exact
paths, sizes, source digests, defaults, and operational settings.
