# Changelog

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
