# times-colab-helpers

Reusable Python helpers for Colab environments, verified checkpoints, scene agents, rendering, MCP, GGUF, benchmarks, and RL experiments.

## Current delivery

- **[Open the fresh Run-all Colab](https://colab.research.google.com/drive/1V9rWrkVRC9SNW0QXWZxxuFR8SUHS1M3w)** — installs the exact private wheel from Drive, verifies its checksum, and calls `ColabWorkflow.run_all()`.
- **[Review the reusable Python implementation](https://github.com/TimeLordRaps/times-colab-helpers/tree/extraction-review)** — package APIs, documentation, tests, and publishing workflow.
- **[Download the complete 251-file source project](https://drive.google.com/file/d/1jFCoQqDWc2OFGYlNVIB4gKmakBQBM65i/view)** — private Drive archive including the preserved historical profiles.

The implementation passed **114 local tests**, a fresh wheel installation, actual fresh and repaired CPU dependency environments, and WebGL rendering checks. No GPU training was started for package validation.

## Transfer status

The full source transfer into GitHub is not complete. Automatic approval review rejected copying the historical private profiles, provenance, and Drive identifiers without explicit authorization for those exact contents. The reusable implementation is on `extraction-review`; that preview branch does not contain the omitted backend/profile files and is not the complete installable distribution. The Colab and complete source archive above include the complete owner workflow.

## PyPI status

The distribution is named `times-colab-helpers`; import it as `times_colab_helpers`. Version 0.1.0 is **not published to PyPI**. Before a public release, owner-specific Drive destinations must move into runtime configuration; the prepared publication workflow checks that boundary. This repository and the model remain private.
