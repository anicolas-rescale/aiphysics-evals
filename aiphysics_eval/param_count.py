"""Best-effort trainable parameter counts for loaded BYOM instances."""

from __future__ import annotations

from typing import Any


def count_model_parameters(model: Any) -> int | None:
    """
    Try to count weight tensors on a BYOM instance.

    Plugins may expose torch modules as attributes (``.model``, ``._model``, …)
    or implement ``count_parameters()`` / ``parameter_count``. Returns None when
    nothing countable is found (e.g. analytical smoke plugins).
    """
    for attr in ("count_parameters", "parameter_count", "num_parameters"):
        value = getattr(model, attr, None)
        if callable(value):
            try:
                n = value()
                if isinstance(n, (int, float)) and n >= 0:
                    return int(n)
            except Exception:
                pass
        elif isinstance(value, (int, float)) and value >= 0:
            return int(value)

    try:
        import torch
        from torch import nn
    except ImportError:
        return None

    total = 0
    seen: set[int] = set()

    def add_module(module: nn.Module) -> None:
        nonlocal total
        mid = id(module)
        if mid in seen:
            return
        seen.add(mid)
        for p in module.parameters():
            total += int(p.numel())

    if isinstance(model, nn.Module):
        add_module(model)

    for name in dir(model):
        if name.startswith("__"):
            continue
        try:
            attr = getattr(model, name)
        except Exception:
            continue
        if isinstance(attr, nn.Module):
            add_module(attr)

    return total if total > 0 else None


def format_parameter_count(n: int | None) -> str | None:
    if n is None:
        return None
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)
