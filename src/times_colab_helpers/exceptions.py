"""Typed errors shared by the dependency-free helper API."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .runtime import CommandResult


class ColabHelpersError(Exception):
    """Base class for recoverable helper errors."""


class IntegrityError(ColabHelpersError):
    """An artifact's paths, bytes, or identity differ from its manifest."""


class UnsafePathError(IntegrityError, ValueError):
    """A path could escape its declared directory or follow a symbolic link."""


class StorageError(ColabHelpersError):
    """An owned checkpoint could not be committed or verified."""


class CapacityError(StorageError):
    """Observed filesystem free space cannot satisfy the requested write."""


class AgreementError(ColabHelpersError):
    """A judge did not agree closely enough with the reference labels."""


class GPUBusyError(ColabHelpersError):
    """No GPU with the requested free memory became available."""


class VisibilityError(ColabHelpersError):
    """A repository is more visible than the operation allows."""


class CommandError(ColabHelpersError):
    """A command failed; ``result`` retains its sanitized diagnostic output."""

    def __init__(self, message: str, result: CommandResult) -> None:
        super().__init__(message)
        self.result = result


class CommandTimeoutError(CommandError, TimeoutError):
    """A command exceeded its explicit timeout and its process group was stopped."""
