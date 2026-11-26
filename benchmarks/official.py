"""Access to code from the official repositories cloned into third_party/ (see third_party/clone.sh)."""

import importlib.util
import os
import sys

THIRD_PARTY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party")


def repo_path(name: str) -> str:
    path = os.path.join(THIRD_PARTY, name)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{path} not found. Run: bash third_party/clone.sh {name}")
    return path


def load_module(repo: str, relpath: str, stubs: dict = None):
    """Imports a single file of an official repository as a standalone module.

    `stubs` maps module names imported by that file to objects standing in for them while it is
    executed, for imports the functions we use do not need (e.g. the repository's own model code).
    """
    path = os.path.join(repo_path(repo), relpath)
    module_name = f"_official_{repo}_{os.path.splitext(relpath)[0].replace(os.sep, '_')}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    saved = {name: sys.modules.get(name) for name in (stubs or {})}
    sys.modules.update(stubs or {})
    try:
        spec.loader.exec_module(module)
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
    sys.modules[module_name] = module
    return module


def import_package(repo: str, package: str, subdir: str = ""):
    """Imports `package` from the official repository (third_party/<repo>/<subdir>), and checks
    that it is not shadowed by another installation of the same package."""
    root = os.path.join(repo_path(repo), subdir)
    if root not in sys.path:
        sys.path.insert(0, root)
    module = importlib.import_module(package)
    origin = (getattr(module, "__file__", None) or list(module.__path__)[0])
    if not os.path.abspath(origin).startswith(os.path.abspath(root)):
        raise ImportError(f"{package} is imported from {origin}, not from {root}; "
                          f"uninstall the other copy or use a separate environment")
    return module
