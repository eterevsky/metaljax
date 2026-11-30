"""pytest plugin for scripts/run_jax_tests.py: test-only helper modules.

Some pinned test files import a helper module that exists in jax's SOURCE
tree but is not shipped in the jax wheel (jax._src.hypothesis_test_util:
state_test.py, hypothesis_test_util_test.py).  The runner loads this plugin
(`-p mj_helpers`, from this directory at the END of PYTHONPATH) only for the
files the pin's helper table names (notes/data/pinned-<pin>-test-helpers.tsv),
with $MJ_HELPER_MODULES = {"<module>": "<abs path of its source file in the
pinned checkout>"}.

At import (before collection) it puts one finder in front of sys.meta_path
that answers for EXACTLY those module names: the rest of the source tree's
jax never shadows the installed one.  The module is compiled from the
read-only tree without writing bytecode next to it (set_data is a no-op).
At the end of the session it writes $MJ_HELPERS_OUT: per module, whether a
test imported it and from which file.
"""

import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import sys

_MAP = {}
_DEFERRED = set()
try:
    _MAP = json.loads(os.environ.get("MJ_HELPER_MODULES") or "{}")
except ValueError:
    _MAP = {}


class _NoBytecodeLoader(importlib.machinery.SourceFileLoader):
    def set_data(self, path, data, *, _mode=0o666):
        return None                     # never write __pycache__ into the tree


class _HelperFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        src = _MAP.get(name)
        if src is None:
            return None
        # a safety net: when the installed package provides the module
        # after all, defer to it (the source tree never shadows the wheel)
        parent, _, leaf = name.rpartition(".")
        if parent:
            try:
                ppath = getattr(sys.modules.get(parent) or
                                importlib.import_module(parent), "__path__",
                                None)
            except Exception:
                ppath = None
            found = ppath is not None and \
                importlib.machinery.PathFinder.find_spec(name, ppath)
        else:                          # a top-level module: sys.path
            found = importlib.machinery.PathFinder.find_spec(name, None)
        if found is not None and found is not False:
            _DEFERRED.add(name)
            return None
        return importlib.util.spec_from_file_location(
            name, src, loader=_NoBytecodeLoader(name, src))


if _MAP:
    sys.meta_path.insert(0, _HelperFinder())


def pytest_sessionfinish(session, exitstatus):
    out = os.environ.get("MJ_HELPERS_OUT")
    if not out:
        return
    mods = {}
    for name, src in _MAP.items():
        m = sys.modules.get(name)
        f = getattr(m, "__file__", None) if m is not None else None
        mods[name] = {"source": src, "imported": m is not None, "file": f,
                      "deferred_to_installed": name in _DEFERRED}
    with open(out, "w") as fh:
        json.dump({"modules": mods}, fh)
