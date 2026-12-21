# Changelog

## 0.4.0

- Add `choice_judge` (stdlib-only at import; lazy Torch import inside the adapter helper):
  - `ChoiceRubric`: order-sensitive, SHA-256 hash-pinned single-token multiple-choice rubrics with verbatim data delimiters, first-listed tie breaking, and continuous probability-weighted `expected_score`.
  - `ChoiceScore`: validated JSONL-ready record keeping unknown/error judgments distinct from numeric scores.
  - `normalize_option_logprobs`, `resolve_option_token_ids`, and `score_choice_with_adapter` (with fail-closed `disable_adapter()` handling and training-mode restoration).
  - `distinct_ngram_ratio`, `repetition_penalty`, `dpo_loss_components`, `PreferencePair`, and `select_preference_pairs` with diversity, margin, length-ratio, and rubric-consistency guards for iterative DPO.
- Base installation remains dependency-free.

## 0.3.1

- Fix `upload_private(repo_type="space")`, which always failed: pass `space_sdk` for a new Space.

## 0.3.0

- Add interval estimates: Wilson, seeded and clustered bootstrap, and bootstrap differences.
- Add judge calibration: Cohen's kappa, per-class precision and recall, a fail-closed
  agreement gate, and blind label sheets for human labels.
- Add `wait_for_gpu` and a `TimeBudget` that persists across notebook sessions.
- Add `resumable_copy` for mounts that fail partway through a file.
- Add private-only Hugging Face upload with hash verification, a read-only visibility
  report and a private-detail scan. Nothing in the library makes a repository public.
- Base installation remains dependency-free.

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
