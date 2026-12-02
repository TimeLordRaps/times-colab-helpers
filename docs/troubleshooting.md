# Troubleshooting

## The PyPI install cannot find the package

The first release must be published before `pip install times-colab-helpers`
works. Until then, install the delivered wheel or use the authenticated GitHub
checkout. Do not substitute a similarly named package.

## A setup phase seems quiet

The process runner emits a heartbeat and writes a phase log. A heartbeat means
the process is alive, not that it is making measurable training progress. The
profile installer also records each dependency operation and its bounded timeout.
Read `logs/<session>/run_report.json` and the phase log. Rerunning uses existing
verified environments and downloads; it does not erase them.

## Google Drive is not mounted

Call `mount_google_drive()` in Colab or allow the explicit Run all flow to mount
it. The registered training workflow refuses to place recovery checkpoints on
temporary Colab disk. Mount/readback checks do not measure your account quota.

## Hugging Face access fails

Set the `HF_TOKEN` Colab secret or environment variable, or use your existing
Hub login. Reading a private model and publishing sources require the appropriate
permissions. The package never changes visibility or buys storage to recover an
authorization or quota failure.

## Profile files do not match

Do not rewrite manifests to conceal a mismatch. Restore the exact installed
package or use a new empty work directory. The materializer preserves matching
files and refuses differing source. New declared code revisions use distinct
package paths; original checkpoint/model identities are separate.

## The renderer or model dependency is absent

Use `workflow.setup("native")` for native scene generation and rendering. The
lightweight helper wheel intentionally does not install a CUDA stack on import.
Use the appropriate environment interpreter for a low-level adapter. Full
scientific replay has its own documented dependency/setup contract.

## The experiment reports no_learning

This is an observed terminal outcome, not an automatic restart signal. Inspect
the group reward variation, verifier outcomes and held-out measurements in the
saved report. Unknown infrastructure/judge outcomes are masked, not scored as
failures. The workflow reuses an exact verified terminal report instead of
silently spending another GPU session on the same experiment.

## HTML output was rejected

Read the attempt report and stop reason. EOS, complete-document extraction,
execution validity and semantic inclusion are separate checks. A token-limited,
malformed or incomplete response is not returned as successful HTML. Supplying
larger explicit budgets changes capacity/time needs; omitting them uses the
remaining verified model context.
