#!/usr/bin/env bash
# Build the MaxText benchmark environment (macOS / Apple silicon).
#
#   scripts/model_bench/setup_maxtext.sh [VENV_PATH]
#
# Creates a venv (default: $METALJAX_BENCH_HOME/maxtext/venv0121), installs metaljax
# editable from this checkout (or from $METALJAX_REPO), then MaxText and its
# accelerator-free dependency set. Every install runs under
# constraints_maxtext.txt, which pins jax/jaxlib 0.12.1 (MaxText's own
# requirements pin jax==0.7.1 and would otherwise downgrade the plugin's ABI)
# and every other package to the recorded jax-0.12 venv, so a rebuild
# reproduces the measured environment instead of resolving whatever PyPI
# serves that day.
#
# Idempotent: re-running reuses the checkout and the uv cache.
#
# Afterwards run convert_checkpoints.sh to produce the Orbax checkpoints.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# METALJAX_REPO: the metaljax checkout to install editable. Defaults to the
# checkout holding this script; set it when running the script from a
# worktree that will not outlive the venv.
REPO_ROOT="${METALJAX_REPO:-$(cd "$HERE/../.." && pwd)}"
BENCH_HOME="${METALJAX_BENCH_HOME:-$HOME/.cache/metaljax-bench}"
MAXTEXT_DIR="$BENCH_HOME/maxtext"
MAXTEXT_REPO="${MAXTEXT_REPO:-$MAXTEXT_DIR/repo}"
# The MaxText source every published maxtext row was measured on: the main
# branch tarball fetched 2026-08-02 (version 0.2.3). The tarball carries no
# git metadata; its files' mtimes (2026-08-02T02:53:44Z, all 1310 of them)
# are the committer date of 9f9ac05, the main-branch merge of #4626.
MAXTEXT_REF="${MAXTEXT_REF:-9f9ac051647f0f03eb93b64329802e5ecc1d3e37}"
VENV="${1:-$MAXTEXT_DIR/venv0121}"
PYTHON_VERSION="${PYTHON_VERSION:-3.13.5}"
CONSTRAINTS="$HERE/constraints_maxtext.txt"

mkdir -p "$MAXTEXT_DIR"

# ---------------------------------------------------------------- checkout
if [ ! -d "$MAXTEXT_REPO/src/maxtext" ]; then
  echo "==> fetching AI-Hypercomputer/maxtext@$MAXTEXT_REF into $MAXTEXT_REPO"
  # A tarball, not a clone: nothing here needs git history.
  curl -sL -o "$MAXTEXT_DIR/maxtext.tar.gz" \
    "https://github.com/AI-Hypercomputer/maxtext/archive/$MAXTEXT_REF.tar.gz"
  tar -xzf "$MAXTEXT_DIR/maxtext.tar.gz" -C "$MAXTEXT_DIR"
  mv "$MAXTEXT_DIR/maxtext-$MAXTEXT_REF" "$MAXTEXT_REPO"
  rm -f "$MAXTEXT_DIR/maxtext.tar.gz"
else
  echo "==> reusing MaxText checkout at $MAXTEXT_REPO"
fi

# ------------------------------------------------------------------- venv
if [ ! -x "$VENV/bin/python" ]; then
  echo "==> creating venv $VENV (python $PYTHON_VERSION)"
  uv venv "$VENV" --python "$PYTHON_VERSION"
else
  # Re-running on an existing venv must not silently move its jax: the
  # jax-0.11.0 venv and the jax-0.12.0.1 venv012 are kept as comparison
  # arms (README_maxtext.md).
  have=$("$VENV/bin/python" -c "import importlib.metadata as m; print(m.version('jax'))" 2>/dev/null || true)
  want=$(sed -n 's/^jax==\([^ ]*\).*/\1/p' "$CONSTRAINTS")
  if [ -n "$have" ] && [ "$have" != "$want" ] && [ "${MAXTEXT_ALLOW_JAX_MOVE:-0}" != 1 ]; then
    echo "refusing: $VENV has jax $have, the constraints pin $want." >&2
    echo "Pass a new venv path, or set MAXTEXT_ALLOW_JAX_MOVE=1 to move it." >&2
    exit 2
  fi
fi
export VIRTUAL_ENV="$VENV"

echo "==> installing metaljax (editable) from $REPO_ROOT"
uv pip install -e "$REPO_ROOT" -c "$CONSTRAINTS"

echo "==> installing MaxText dependencies"
uv pip install -r "$HERE/requirements_maxtext_macos.txt" -c "$CONSTRAINTS"

# tokamax pins its own jax; --no-deps keeps ours. Its transitive imports
# (immutabledict/einshape/typeguard) are in requirements_maxtext_macos.txt.
# PINNED to 0.0.12: 0.0.13+ (2026-08-18 on) imports xprof unconditionally
# (tokamax/_src/benchmarking.py), and xprof's native module SIGSEGVs when
# grain was imported first -- see README_maxtext.md, blocker 7.
echo "==> installing tokamax 0.0.12 (--no-deps)"
uv pip install --no-deps "tokamax==0.0.12"

echo "==> installing maxtext (--no-deps; its extras are TPU/CUDA only)"
uv pip install --no-deps -e "$MAXTEXT_REPO"

echo "==> verifying"
"$VENV/bin/python" - <<'PY'
import importlib.metadata as md
import importlib.util
for p in ("jax", "jaxlib", "metaljax", "maxtext", "flax", "drjax", "tokamax",
          "orbax-checkpoint", "qwix", "grain"):
    try:
        print(f"  {p:18s} {md.version(p)}")
    except md.PackageNotFoundError:
        print(f"  {p:18s} MISSING")
assert md.version("jax") == "0.12.1", "jax was moved off 0.12.1"
assert md.version("jaxlib") == "0.12.1", "jaxlib was moved off 0.12.1"
# flax <= 0.12.9 subclasses the renamed hijax.HiPrimitive (import error on
# jax >= 0.11.2); 0.12.11 shipped a traverse_util break that 0.12.12 reverted.
assert md.version("flax") == "0.12.12", "flax must be 0.12.12 (never 0.12.11)"
# drjax 0.2.0 imports jax.experimental.shard_alike (gone since jax 0.11.2).
assert md.version("drjax") != "0.2.0", "drjax 0.2.0 does not import on jax 0.12"
assert md.version("tokamax") == "0.0.12", "tokamax 0.0.13+ drags in xprof"
# qwix 0.1.8's QtProvider.dot_general rejects jax 0.12.1's reduction_order=.
assert md.version("qwix") == "0.1.10", "qwix must be 0.1.10 (0.1.8 breaks on jax 0.12.1)"
assert importlib.util.find_spec("xprof") is None, "xprof installed (grain clash)"
PY

# grain first, then tokamax: the order maxtext's decode path imports them in,
# and the one that SIGSEGVs when a tokamax with an xprof dependency slipped in.
"$VENV/bin/python" -c "import grain, tokamax" \
  && echo "  grain+tokamax import OK" \
  || { echo "  'import grain, tokamax' FAILED (xprof/grain clash?)"; exit 1; }

DECOUPLE_GCLOUD=TRUE JAX_PLATFORMS=cpu KMP_DUPLICATE_LIB_OK=TRUE \
  "$VENV/bin/python" -c "
from maxtext.configs import pyconfig
from maxtext.inference.maxengine import maxengine
print('  maxtext imports OK')" >/dev/null 2>&1 \
  && echo "  maxtext imports OK" || { echo "  maxtext import FAILED"; exit 1; }

cat <<EOF

Done. Environment: $VENV
Next: $HERE/convert_checkpoints.sh "$VENV"
Then: JAX_PLATFORMS=metal $VENV/bin/python $HERE/adapter_maxtext.py qwen3-06b-maxtext
EOF
