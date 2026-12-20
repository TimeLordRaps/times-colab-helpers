# Changelog

## 0.2.1

- Add an opt-in, bounded POSIX training journal with caller-owned checkpoint state.
- Add append-only checkpoint mirroring and explicit ticket-based recovery. A failed
  publication does not overwrite or prune any previously verified generation.
- Keep the existing storage API, optional dependencies, and publisher unchanged.
  No claim of GPU replay equivalence or Drive service durability.

## 0.2.0

- Introduce a model-agnostic public API for training, judging, ranking, RL and RSI.
- Add explicit compatible-HTTP and in-process model clients with bounded retries.
- Preserve unknown judgments, exact resume identities and deterministic selections.
- Add paired model benchmark reporting and separately resumable generation.
- Add supervised training and GRPO adapters with optional heavy dependencies.
- Add bounded improvement orchestration with held-out promotion gates.
- Keep verified storage, process management, source profiles and HTML/MCP/GGUF helpers.
- Exclude account profiles, private data, model weights and experiment history.
- Add source/distribution privacy checks and cross-platform tests.
