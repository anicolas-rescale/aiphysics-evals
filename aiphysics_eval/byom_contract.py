"""Bring-your-own-model contract.

Plugins subclass ``AIPhysicsModel``. ``RescaleCustomModel`` is an alias so
older plugins keep loading. This package does not import a private SDK.

Nov 2026 branding handover: the canonical base class is ``AIPhysicsModel``.
``RescaleCustomModel`` is kept as a module-level alias so existing plugins keep
loading without edits.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ParameterSpec:
    name: str
    default: float


@dataclass
class OutputSpec:
    point_fields: list[str] = field(default_factory=list)
    global_outputs: list[str] = field(default_factory=list)


@dataclass
class CustomInferenceResult:
    mesh: Any = None
    global_outputs: dict[str, float] = field(default_factory=dict)


class AIPhysicsModel(ABC):
    """Base class for Bring-Your-Own-Model plugins."""

    requires_mesh: bool = True

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)

    @abstractmethod
    def describe_parameters(self) -> list[ParameterSpec]:
        ...

    @abstractmethod
    def describe_outputs(self) -> OutputSpec:
        ...

    @abstractmethod
    def run_inference(
        self, mesh: Any, parameters: dict[str, float]
    ) -> CustomInferenceResult:
        ...


# Backwards-compat alias: pre-Nov-2026 plugins subclass this name directly.
# Keep both names importable so neither the old nor the new sample breaks.
RescaleCustomModel = AIPhysicsModel

__all__ = [
    "AIPhysicsModel",
    "RescaleCustomModel",
    "ParameterSpec",
    "OutputSpec",
    "CustomInferenceResult",
]
