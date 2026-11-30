"""METALJAX_MATMUL_PRECISION is THE precision switch; MLX's own variables
are not an interface (Oleg, 2026-11-30).

Under `high` (the default) and `highest`, an exported MLX_ENABLE_TF32 /
MLX_METAL_GPU_ARCH that disagrees with the mode is overridden, with exactly
one warning per process (the loader's, through `logging`; the plugin's
static initializer then finds nothing to change).  Under `default` (MLX's
own behaviour) an exported MLX_ENABLE_TF32 is honoured.  Nothing exported:
no warning in any mode.  Each case runs in a child process with a clean
environment, since MLX reads these variables once per process.
"""

import os
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
GUARD = str(HERE / "test_f32_nax_guard.py")


def _env(**extra):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("MLX_") and k not in (
               "METALJAX_MATMUL_PRECISION", "METALJAX_PRECISION_APPLIED")}
    env.update(JAX_PLATFORMS="metal,cpu", **extra)
    return env


def _guard(**extra):
    """Run test_f32_nax_guard.py (all four f32-on-NAX shapes) in a child;
    -p no:logging and -s let the loader's warning reach stderr."""
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", GUARD, "-q", "-s",
         "-p", "no:logging", "-p", "no:cacheprovider"],
        cwd=str(HERE), env=_env(**extra), capture_output=True, text=True,
        timeout=600)
    return proc, proc.stdout + proc.stderr


def _warnings(text, var):
    return text.count(f"metaljax: ignoring {var}=")


def test_exported_tf32_is_overridden_under_high():
    proc, text = _guard(MLX_ENABLE_TF32="1")
    assert proc.returncode == 0 and "4 passed" in text, text[-800:]
    assert _warnings(text, "MLX_ENABLE_TF32") == 1, text[-800:]
    assert "METALJAX_MATMUL_PRECISION=high" in text


def test_exported_tf32_is_honoured_under_default():
    # exported 0 under `default`: honoured (f32 stays exact), no warning
    proc, text = _guard(MLX_ENABLE_TF32="0", METALJAX_MATMUL_PRECISION="default")
    assert proc.returncode == 0 and "4 passed" in text, text[-800:]
    assert "metaljax: ignoring" not in text, text[-800:]


def test_exported_nax_arch_is_overridden_under_highest():
    proc, text = _guard(MLX_METAL_GPU_ARCH="applegpu_g17s",
                        METALJAX_MATMUL_PRECISION="highest")
    assert proc.returncode == 0 and "4 passed" in text, text[-800:]
    assert _warnings(text, "MLX_METAL_GPU_ARCH") == 1, text[-800:]
    assert _warnings(text, "MLX_ENABLE_TF32") == 0, text[-800:]
    # and the value MLX will read, after the plugin has loaded: os.environ
    # and the C library's getenv
    out = _child(GETENV_AFTER_LOAD, MLX_METAL_GPU_ARCH="applegpu_g17s",
                 METALJAX_MATMUL_PRECISION="highest")
    assert "PY applegpu_g16g C applegpu_g16g" in out, out[-800:]


GETENV_AFTER_LOAD = (
    "import ctypes, os, jax\n"
    "jax.devices('metal')\n"
    "libc = ctypes.CDLL(None); libc.getenv.restype = ctypes.c_char_p\n"
    "print('PY', os.environ.get('MLX_METAL_GPU_ARCH'), 'C',"
    " (libc.getenv(b'MLX_METAL_GPU_ARCH') or b'').decode())\n")


def _child(code, **extra):
    proc = subprocess.run([sys.executable, "-B", "-c", code], env=_env(**extra),
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-800:]
    return proc.stdout + proc.stderr


# libc's view (what MLX's config::get reads) after the plugin loaded --
# os.environ cannot see what the C++ static initializer wrote.
CVIEW = ("libc = ctypes.CDLL(None); libc.getenv.restype = ctypes.c_char_p\n"
         "c = lambda k: (libc.getenv(k.encode()) or b'-').decode()\n"
         "print('C', 'TF32', c('MLX_ENABLE_TF32'), 'ARCH',"
         " c('MLX_METAL_GPU_ARCH'), 'OPS', c('MLX_MAX_OPS_PER_BUFFER'),"
         " 'REC', c('METALJAX_PRECISION_APPLIED'))\n")


def _dylib():
    p = os.environ.get("METALJAX_PLUGIN_PATH")
    if p:
        return p
    import jax_plugins.metal as loader  # the loader's own resolution
    p = loader._library_path()
    assert p is not None, "no plugin dylib to load"
    return str(p)


def test_plugin_alone_overrides_and_warns():
    # The C++ copy on its own: dlopen the plugin dylib without the Python
    # loader (a C++ embedder's view); its static initializer applies the
    # rule and warns once on stderr.
    load = f"import ctypes\nctypes.CDLL({_dylib()!r})\n" + CVIEW
    out = _child(load, MLX_ENABLE_TF32="1")
    assert out.count("metaljax: ignoring MLX_ENABLE_TF32=1") == 1, out[-800:]
    assert "C TF32 0 " in out and "MLX_ENABLE_TF32=0" in out, out[-800:]
    # `default`: an export is honoured, nothing exported -> 1, no warning
    out = _child(load, METALJAX_MATMUL_PRECISION="default", MLX_ENABLE_TF32="0")
    assert "C TF32 0 " in out and "metaljax:" not in out, out[-800:]
    out = _child(load, METALJAX_MATMUL_PRECISION="default")
    assert "C TF32 1 " in out and "metaljax:" not in out, out[-800:]
    # a record without the "<pid>:" prefix is ignored (as in the loader):
    # the export is then the user's, overridden with a warning
    out = _child(load, MLX_ENABLE_TF32="1",
                 METALJAX_PRECISION_APPLIED="MLX_ENABLE_TF32=1")
    assert out.count("metaljax: ignoring MLX_ENABLE_TF32=1") == 1, out[-800:]
    # a highest-parent's arch pin inherited by a `high` embedder: kept, one note
    out = _child(load, MLX_METAL_GPU_ARCH="applegpu_g16g", MLX_ENABLE_TF32="0",
                 METALJAX_PRECISION_APPLIED=(
                     "1:MLX_ENABLE_TF32=0,MLX_METAL_GPU_ARCH=applegpu_g16g"))
    assert "C TF32 0 ARCH applegpu_g16g" in out, out[-800:]
    assert out.count("metaljax: note: keeping MLX_METAL_GPU_ARCH") == 1, out[-800:]


LOADED = "import ctypes, jax\njax.devices('metal')\n" + CVIEW


@pytest.mark.parametrize("mode", [None, "high", "highest", "default"])
def test_nothing_exported_no_warning(mode):
    extra = {} if mode is None else {"METALJAX_MATMUL_PRECISION": mode}
    out = _child(LOADED, **extra)
    assert "metaljax:" not in out, out[-800:]
    want = {None: ("0", "-"), "high": ("0", "-"),
            "highest": ("0", "applegpu_g16g"), "default": ("1", "-")}[mode]
    assert f"C TF32 {want[0]} ARCH {want[1]} " in out, out[-800:]


def test_inherited_values_are_honoured_not_erased():
    # A `default` child of a `high` parent (the parent's 0 and its record,
    # inherited): keeps the 0 -- nothing is erased -- and says so once.
    out = _child(LOADED, MLX_ENABLE_TF32="0",
                 METALJAX_PRECISION_APPLIED="1:MLX_ENABLE_TF32=0",
                 METALJAX_MATMUL_PRECISION="default")
    assert "C TF32 0 " in out and "metaljax: ignoring" not in out, out[-800:]
    assert out.count("metaljax: note: keeping MLX_ENABLE_TF32=0") == 1, out[-800:]
    # ... while the child's OWN 0 (no record) is just honoured, no note
    out = _child(LOADED, MLX_ENABLE_TF32="0",
                 METALJAX_MATMUL_PRECISION="default")
    assert "C TF32 0 " in out and "metaljax:" not in out, out[-800:]
    # a `high` child of a `highest` parent: keeps the arch pin, one note
    out = _child(LOADED, MLX_ENABLE_TF32="0",
                 MLX_METAL_GPU_ARCH="applegpu_g16g",
                 METALJAX_PRECISION_APPLIED=(
                     "1:MLX_ENABLE_TF32=0,MLX_METAL_GPU_ARCH=applegpu_g16g"))
    assert "C TF32 0 ARCH applegpu_g16g" in out, out[-800:]
    assert out.count("metaljax: note: keeping MLX_METAL_GPU_ARCH") == 1, out[-800:]
    # a record naming any other variable is ignored: an exported budget stays
    out = _child(LOADED, MLX_MAX_OPS_PER_BUFFER="200",
                 METALJAX_PRECISION_APPLIED="1:MLX_MAX_OPS_PER_BUFFER=200")
    assert "C TF32 0 ARCH - OPS 200 " in out, out[-800:]
    # a `high` child of a `default` parent: the parent's 1 (metaljax wrote it)
    # is overridden silently
    out = _child(LOADED, MLX_ENABLE_TF32="1",
                 METALJAX_PRECISION_APPLIED="1:MLX_ENABLE_TF32=1")
    assert "C TF32 0 " in out and "metaljax:" not in out, out[-800:]
    # the reviewer's case: a `default` parent with the USER's own 1 records
    # nothing for it, so a `high` child warns when it overrides that 1
    out = _child(LOADED, MLX_ENABLE_TF32="1",
                 METALJAX_PRECISION_APPLIED="1:")
    assert out.count("metaljax: ignoring MLX_ENABLE_TF32=1") == 1, out[-800:]
