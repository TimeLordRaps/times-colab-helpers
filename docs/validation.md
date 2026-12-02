# Validation of version 0.1.1

These observations were collected on 2026-12-02 while extracting the package.
CPU installer observations were recorded for 0.1.0; the native installer
implementation is unchanged in 0.1.1. Final profile, source-transport and
packaging checks were repeated for 0.1.1.
They distinguish software checks from model evaluation. No model weights were
loaded or downloaded, and no GPU training was started for package validation.

## Executed checks

| Check | Observed result |
| --- | --- |
| Unit and integration suite | 127 passed in 18.59 seconds; see `validation.json` |
| Ruff lint and formatting | Passed |
| Wheel and source distribution | Built and checked with Twine |
| Distribution inventory | 51 public backend files verified; one exact owner manifest is supplied externally; historical private profiles and weights excluded |
| Fresh wheel installation | Imported outside the checkout; bundled profile verified and materialized |
| Generic environment creation | Actual isolated environment created without ensurepip |
| Partial environment repair | Actual damaged pip installation recovered; dependency check passed |
| Native CPU environment | Actual fresh installation completed in 131.37 seconds |
| Native partial environment repair | Actual recovery/reuse completed in 9.47 seconds |
| CPU rendering | Three actual WebGL frames per run, without page or network errors |
| Framework imports | Torch 2.14.1+cpu, torchvision 0.29.1+cpu, Transformers 5.17.0 |

The renderer used a known-good diagnostic scene, not model output. The ordinary
browser download endpoint returned HTTP 403; the pinned, hash-verified official
Chrome fallback completed successfully. Both native installations passed
`pip check`. The CPU tensor probe produced the expected sum of 6.

The final package tests cover isolation, dependency recovery, secret redaction,
process cancellation, checkpoint ownership and retention, source verification,
CLI argument contracts, MCP configuration, workflow phase reporting, and
historical scientific-profile continuity. Windows-specific liveness behavior is
also covered with API fixtures; native Windows execution is a separate CI job.

## Scientific continuity

The original release source is preserved in the private replay profile. The
portable copy changes the benchmark mirror's personal Drive destination to an
explicit runtime setting. Its amendment does not change the registered
RL experiment's identity:

```text
78286207136faa08434f8adcdb169c8687f4f0fe3196b0204681553cd84f285f
```

All 83 original scientific modules remain functionally available in the private
profile. Eighty-one are byte-identical; two consumer-transport modules have an
explicit amendment replacing an encoded source payload with 20 readable files.
All 20 emitted consumer files match their original bytes, and actual offline
configuration reproduces the original campaign identity.

## Scope of the evidence

These checks establish package, installer and adapter behavior in the tested
environments. They do not establish a new model-quality result, completion of a
live Colab run, GPU memory capacity, a new benchmark score, or independent Drive
service durability. GitHub Actions results are recorded by their own runs. PyPI
publication is an explicit owner action and was not performed by extraction.
