"""Load the ORIGINAL project's modules by explicit file path (no sys.path, no working-directory assumptions)."""
from __future__ import annotations

import importlib.util
import sys
from types import ModuleType

import config


class OriginalModuleError(RuntimeError):
    pass


def load(name: str) -> ModuleType:
    key = f"ted_original_{name}"
    if key in sys.modules:
        return sys.modules[key]
    path = config.PROJECT_ROOT / f"{name}.py"
    if not path.is_file():
        raise OriginalModuleError(f"Original module not found: {path}")
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:
        sys.modules.pop(key, None)
        raise OriginalModuleError(f"Original module {path} failed to import: {exc!r}") from exc
    return mod


def ensure_project_on_path() -> None:
    """Joblib vectorizers may reference helper functions from the original package (e.g. module3), so the
    project root is APPENDED to sys.path (lowest priority) so it can never shadow this app's own modules."""
    root = str(config.PROJECT_ROOT)
    if root not in sys.path:
        sys.path.append(root)
