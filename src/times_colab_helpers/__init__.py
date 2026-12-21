"""General-purpose, explicit helpers for model development and Colab experiments.

Importing the library never authenticates, downloads, installs, starts a model,
mounts storage, trains, or publishes. Every model and dataset is caller-supplied.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.4.0"

_EXPORTS = {
    "ColabWorkflow": ("workflow", "ColabWorkflow"),
    "Workflow": ("workflow", "Workflow"),
    "WorkflowResult": ("workflow", "WorkflowResult"),
    "StepContext": ("workflow", "StepContext"),
    "Environment": ("environments", "Environment"),
    "FullConfig": ("full_stage", "FullConfig"),
    "full_stage_identity": ("full_stage", "full_stage_identity"),
    "run_full": ("full_stage", "run_full"),
    "MirrorTicket": ("durable_mirror", "MirrorTicket"),
    "DurableCheckpointMirror": ("durable_mirror", "DurableCheckpointMirror"),
    "DriveCheckpointStore": ("storage", "DriveCheckpointStore"),
    "mount_google_drive": ("storage", "mount_google_drive"),
    "storage_capacity": ("storage", "storage_capacity"),
    "run_command": ("runtime", "run_command"),
    "hardware_info": ("runtime", "hardware_info"),
    "hash_file": ("artifacts", "hash_file"),
    "verify_manifest": ("artifacts", "verify_manifest"),
    "read_jsonl": ("datasets", "read_jsonl"),
    "write_jsonl": ("datasets", "write_jsonl"),
    "dataset_fingerprint": ("datasets", "dataset_fingerprint"),
    "split_dataset": ("datasets", "split_dataset"),
    "ModelClient": ("clients", "ModelClient"),
    "ChatClient": ("clients", "ChatClient"),
    "FunctionClient": ("clients", "FunctionClient"),
    "Criterion": ("judging", "Criterion"),
    "Rubric": ("judging", "Rubric"),
    "LMJudge": ("judging", "LMJudge"),
    "DatasetJudge": ("judging", "DatasetJudge"),
    "Judgment": ("judging", "Judgment"),
    "PairwiseJudgment": ("judging", "PairwiseJudgment"),
    "rank_results": ("judging", "rank_results"),
    "top_k": ("judging", "top_k"),
    "Benchmark": ("benchmarks", "Benchmark"),
    "BenchmarkResult": ("benchmarks", "BenchmarkResult"),
    "TrainingConfig": ("training", "TrainingConfig"),
    "LoRAConfig": ("training", "LoRAConfig"),
    "SFTTraining": ("training", "SFTTraining"),
    "TrainingResult": ("training", "TrainingResult"),
    "RLConfig": ("rl", "RLConfig"),
    "GRPOTraining": ("rl", "GRPOTraining"),
    "RewardResult": ("rewards", "RewardResult"),
    "WeightedReward": ("rewards", "WeightedReward"),
    "LengthPenalty": ("rewards", "LengthPenalty"),
    "verifier_reward": ("rewards", "verifier_reward"),
    "RSIConfig": ("rsi", "RSIConfig"),
    "Evaluation": ("rsi", "Evaluation"),
    "Candidate": ("rsi", "Candidate"),
    "RSIExperiment": ("rsi", "RSIExperiment"),
    "IterationContext": ("rsi", "IterationContext"),
    "RSIResult": ("rsi", "RSIResult"),
    "Profile": ("profiles", "Profile"),
    "ScientificWorkflow": ("scientific", "ScientificWorkflow"),
    "SceneAgent": ("scenes", "SceneAgent"),
    "MCPServer": ("mcp", "MCPServer"),
    "GGUFModel": ("gguf", "GGUFModel"),
    "extract_complete_html": ("html", "extract_complete_html"),
    "Interval": ("stats", "Interval"),
    "wilson_interval": ("stats", "wilson_interval"),
    "bootstrap_interval": ("stats", "bootstrap_interval"),
    "difference_interval": ("stats", "difference_interval"),
    "cohen_kappa": ("agreement", "cohen_kappa"),
    "AgreementReport": ("agreement", "AgreementReport"),
    "agreement_report": ("agreement", "agreement_report"),
    "require_agreement": ("agreement", "require_agreement"),
    "blind_label_sheet": ("agreement", "blind_label_sheet"),
    "read_labels": ("agreement", "read_labels"),
    "wait_for_gpu": ("session", "wait_for_gpu"),
    "TimeBudget": ("session", "TimeBudget"),
    "resumable_copy": ("transfer", "resumable_copy"),
    "CopyReceipt": ("transfer", "CopyReceipt"),
    "upload_private": ("hub", "upload_private"),
    "remote_mismatches": ("hub", "remote_mismatches"),
    "visibility_report": ("hub", "visibility_report"),
    "find_private_details": ("hub", "find_private_details"),
    "UploadReceipt": ("hub", "UploadReceipt"),
    "Visibility": ("hub", "Visibility"),
    "ChoiceRubric": ("choice_judge", "ChoiceRubric"),
    "ChoiceScore": ("choice_judge", "ChoiceScore"),
    "PreferencePair": ("choice_judge", "PreferencePair"),
    "choice_judge_identity": ("choice_judge", "choice_judge_identity"),
    "normalize_option_logprobs": ("choice_judge", "normalize_option_logprobs"),
    "resolve_option_token_ids": ("choice_judge", "resolve_option_token_ids"),
    "score_choice_with_adapter": ("choice_judge", "score_choice_with_adapter"),
    "distinct_ngram_ratio": ("choice_judge", "distinct_ngram_ratio"),
    "repetition_penalty": ("choice_judge", "repetition_penalty"),
    "dpo_loss_components": ("choice_judge", "dpo_loss_components"),
    "select_preference_pairs": ("choice_judge", "select_preference_pairs"),
}
__all__ = ["__version__", *_EXPORTS]


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, symbol = _EXPORTS[name]
    value = getattr(import_module(f"{__name__}.{module}"), symbol)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
