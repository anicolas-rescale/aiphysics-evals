"""Discover and load an AIPhysicsModel subclass from a plugin directory.

The legacy ``RescaleCustomModel`` name is still exported from
``aiphysics_eval.byom_contract`` as an alias, so pre-Nov-2026 plugins keep
loading unchanged. New error messages use the canonical name.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from aiphysics_eval.byom_contract import AIPhysicsModel


def load_byom_class(plugin_dir: Path) -> type[AIPhysicsModel]:
    plugin_dir = plugin_dir.resolve()
    init_py = plugin_dir / "__init__.py"
    if not init_py.is_file():
        raise FileNotFoundError(f"BYOM plugin missing __init__.py: {plugin_dir}")

    module_name = f"aiphysics_byom_plugin_{plugin_dir.name}"
    spec = importlib.util.spec_from_file_location(
        module_name,
        init_py,
        submodule_search_locations=[str(plugin_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load plugin from {plugin_dir}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    # Allow `from aiphysics_eval.byom_contract import ...` inside plugin
    # and relative imports within the package.
    package_root = str(plugin_dir.parent)
    if package_root not in sys.path:
        sys.path.insert(0, package_root)
    eval_root = str(Path(__file__).resolve().parents[1])
    if eval_root not in sys.path:
        sys.path.insert(0, eval_root)

    spec.loader.exec_module(module)
    return _find_custom_model_class(module, plugin_dir)


def _find_custom_model_class(
    module: ModuleType, plugin_dir: Path
) -> type[AIPhysicsModel]:
    found: list[type[AIPhysicsModel]] = []
    for value in vars(module).values():
        if (
            isinstance(value, type)
            and issubclass(value, AIPhysicsModel)
            and value is not AIPhysicsModel
        ):
            found.append(value)
    if len(found) == 0:
        raise TypeError(
            f"No AIPhysicsModel subclass in {plugin_dir / '__init__.py'}"
        )
    if len(found) > 1:
        names = ", ".join(cls.__name__ for cls in found)
        raise TypeError(
            f"Expected exactly one AIPhysicsModel subclass, found: {names}"
        )
    return found[0]


def instantiate_byom(plugin_dir: Path) -> AIPhysicsModel:
    cls = load_byom_class(plugin_dir)
    return cls(plugin_dir)
