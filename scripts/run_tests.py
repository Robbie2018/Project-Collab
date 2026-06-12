"""Minimal test runner for environments without pytest.

Prefer `pytest` when available — this exists so the suite can run in
network-restricted sandboxes. Supports the subset of pytest used by this
project: module/class test functions, @pytest.fixture (incl. params + request),
tmp_path, and pytest.raises.

Usage: python scripts/run_tests.py [substring-filter]
"""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import shutil
import sys
import tempfile
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _build_pytest_shim() -> types.ModuleType:
    shim = types.ModuleType("pytest")

    def fixture(func=None, *, params=None):
        def wrap(f):
            f._is_fixture = True
            f._params = params
            return f
        return wrap(func) if func else wrap

    @contextlib.contextmanager
    def raises(exc_type):
        class Info:
            value = None
        info = Info()
        try:
            yield info
        except exc_type as e:
            info.value = e
        else:
            raise AssertionError(f"did not raise {exc_type.__name__}")

    class _Mark:
        def __getattr__(self, name):
            def deco(*a, **k):
                return a[0] if a and callable(a[0]) else deco
            return deco

    shim.fixture = fixture
    shim.raises = raises
    shim.mark = _Mark()
    shim.skip = lambda *a, **k: (_ for _ in ()).throw(SkipTest(*a))
    return shim


class SkipTest(Exception):
    pass


class Request:
    def __init__(self, param):
        self.param = param


def _resolve_fixture(name, module, tmp_dirs, param=None, cache=None):
    cache = cache if cache is not None else {}
    if name in cache:
        return cache[name]
    if name == "tmp_path":
        d = Path(tempfile.mkdtemp(prefix="blurtest_"))
        tmp_dirs.append(d)
        cache[name] = d
        return d
    if name == "request":
        return Request(param)
    fn = getattr(module, name, None)
    if fn is None or not getattr(fn, "_is_fixture", False):
        raise RuntimeError(f"unknown fixture: {name}")
    kwargs = {
        p: _resolve_fixture(p, module, tmp_dirs, param, cache)
        for p in inspect.signature(fn).parameters
    }
    value = fn(**kwargs)
    cache[name] = value
    return value


def _fixture_params(func, module):
    """If any requested fixture is parametrized, return its params list."""
    for p in inspect.signature(func).parameters:
        fn = getattr(module, p, None)
        if fn is not None and getattr(fn, "_params", None):
            return fn._params
    return [None]


def _run_one(func, module, param):
    tmp_dirs: list[Path] = []
    try:
        cache: dict = {}
        kwargs = {
            p: _resolve_fixture(p, module, tmp_dirs, param, cache)
            for p in inspect.signature(func).parameters
            if p != "self"
        }
        func(**kwargs)
    finally:
        for d in tmp_dirs:
            shutil.rmtree(d, ignore_errors=True)


def _collect(module):
    items = []
    for name, obj in vars(module).items():
        if name.startswith("test_") and inspect.isfunction(obj):
            items.append((name, obj))
        elif name.startswith("Test") and inspect.isclass(obj):
            for mname, m in vars(obj).items():
                if mname.startswith("test_") and inspect.isfunction(m):
                    instance = obj()
                    items.append((f"{name}::{mname}", getattr(instance, mname)))
    return items


def main() -> int:
    if "pytest" not in sys.modules:
        try:
            import pytest  # noqa: F401
        except ImportError:
            sys.modules["pytest"] = _build_pytest_shim()

    name_filter = sys.argv[1] if len(sys.argv) > 1 else ""
    test_files = sorted((ROOT / "tests").rglob("test_*.py"))
    passed = failed = 0
    failures = []

    for path in test_files:
        spec = importlib.util.spec_from_file_location(path.stem + "_" + path.parent.name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name, func in _collect(module):
            full = f"{path.relative_to(ROOT)}::{name}"
            if name_filter and name_filter not in full:
                continue
            target = func.__func__ if inspect.ismethod(func) else func
            for param in _fixture_params(target, module):
                label = full + (f"[{param}]" if param is not None else "")
                try:
                    _run_one(func, module, param)
                    passed += 1
                    print(f"PASS  {label}")
                except SkipTest:
                    print(f"SKIP  {label}")
                except Exception:
                    failed += 1
                    failures.append((label, traceback.format_exc()))
                    print(f"FAIL  {label}")

    print(f"\n{passed} passed, {failed} failed")
    for label, tb in failures:
        print(f"\n--- {label} ---\n{tb}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
