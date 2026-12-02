"""Reusable, explicit helpers for reproducible Colab workflows.

The base import uses only the Python standard library. Installation and import
do not authenticate, mount Drive, inspect GPUs, start training, or upload files.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.1.0"

_EXPORTS = {
    "ColabWorkflow": ("workflow", "ColabWorkflow"),
    "WorkflowResult": ("workflow", "WorkflowResult"),
    "Profile": ("profiles", "Profile"),
    "Environment": ("environments", "Environment"),
    "RunResult": ("_commands", "RunResult"),
    "available_profiles": ("profiles", "available_profiles"),
    "SceneAgent": ("scenes", "SceneAgent"),
    "MCPServer": ("mcp", "MCPServer"),
    "GGUFModel": ("gguf", "GGUFModel"),
    "Benchmark": ("benchmarks", "Benchmark"),
    "RLExperiment": ("rlvr", "RLExperiment"),
    "ScientificWorkflow": ("scientific", "ScientificWorkflow"),
    "DriveCheckpointStore": ("storage", "DriveCheckpointStore"),
    "mount_google_drive": ("storage", "mount_google_drive"),
    "hardware_info": ("runtime", "hardware_info"),
    "run_command": ("runtime", "run_command"),
    "hash_file": ("artifacts", "hash_file"),
    "verify_manifest": ("artifacts", "verify_manifest"),
    "extract_complete_html": ("html", "extract_complete_html"),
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
