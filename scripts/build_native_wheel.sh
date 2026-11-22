#!/usr/bin/env bash
# Build THE release wheel from the GATED bundle and prove it carries it.
#
#   scripts/build_native_wheel.sh --bundle <frozen-dir> --gate-dir <gate dir> \
#       [--out <dir>]
#
#   --bundle    the frozen bundle every gate step measured
#               (~/.cache/metaljax-bench/frozen-<tag>-<sha8>/, made by
#               scripts/release/plugin_identity.py freeze; its plugin path is
#               accepted too)
#   --gate-dir  the release gate directory (~/.cache/metaljax-bench/logs/
#               release-gate/<date>/) whose plugin.txt holds the identity
#               every step recorded
# Both are REQUIRED: there is no default and no fallback.  (Until 0.12.0 a
# missing --dylib fell back to logs/mlx-vendoring/frozen-path.txt -- by then
# naming the 0.11.9 single-file plugin -- and the MLX runtime always came
# from src/metaljax/lib/mlx, i.e. whatever was vendored at wheel time, not
# what the gate measured.)
#
# Release rule 1: every number in a release table comes from the release
# binary.  So the wheel's binaries are COPIED from the bundle, not rebuilt:
# hatch_build.py copies METALJAX_NATIVE_DYLIB (the bundle's plugin) and
# force-includes METALJAX_VENDORED_MLX (the bundle's mlx/: libmlx_metaljax,
# libjaccl_metaljax, mlx.metallib, VENDOR_STAMP) byte for byte -- nothing in
# the build re-signs a dylib or rewrites an install name (no codesign,
# install_name_tool or strip runs; hatchling only zips) -- and the Python
# files are this tree's src/ (jax_plugins/metal/__init__.py,
# metaljax/__init__.py).  After the build,
#     scripts/release/plugin_identity.py verify-wheel
# proves it: the bundle still matches its MANIFEST; the plugin, both MLX
# libraries, the metallib and VENDOR_STAMP INSIDE the wheel hash to the
# MANIFEST; the wheel carries no other binary or stray file; and the
# identity recomputed from the bundle's binaries plus the WHEEL's Python
# files equals the identity in the gate's plugin.txt -- i.e. the wheel's
# loader is byte for byte the one every gate step imported -- and its
# dist-info (entry point, Requires-Dist, the tag hatch_build.py declares)
# is the release's.  Any mismatch fails the build (exit 1).
#
# A WHEEL THAT FAILED NEVER SITS UNDER A PUBLISHABLE NAME (fix round 5): the
# build happens in a temporary directory, and only a wheel that passed
# verify-wheel is moved into --out (with verify-wheel.json, whose
# wheel_sha256 the upload steps check).  A failed one is moved to
# <out>/<name>.whl.UNVERIFIED (kept for inspection) and the script exits 1;
# every older *.whl / verify-wheel.json in --out is removed first, so --out
# holds either exactly one verified wheel or none.
#
# What ships:
#   jax_plugins/metal/__init__.py   the loader
#   metaljax/__init__.py            __version__ only
#   metaljax/lib/libmetal_pjrt_native.dylib
#   metaljax/lib/mlx/lib/{libmlx_metaljax,libjaccl_metaljax}.dylib,
#                       mlx.metallib, ../VENDOR_STAMP
#
# NB the build hook copies the plugin into <tree>/src/metaljax/lib/
# (gitignored), replacing a dev build there: after a release build the
# tree's default plugin IS the release plugin.
# hatch_build.py asserts __version__ == the pyproject version before
# building anything, and refuses a prebuilt plugin without its runtime.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${MJ_PY:-}
if [ -z "$PY" ]; then
  if [ -x "$ROOT/.venv/bin/python" ]; then PY=$ROOT/.venv/bin/python
  else PY=$(dirname "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)")/.venv/bin/python; fi
fi
BUNDLE=""
GATE=""
OUT=$HOME/.cache/metaljax-bench/wheels-vendored/native
usage() { echo "usage: $0 --bundle <frozen-dir> --gate-dir <gate dir> [--out <dir>]" >&2; exit 2; }

BADARG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --bundle) BUNDLE=${2:-}; shift ;;
    --gate-dir) GATE=${2:-}; shift ;;
    --out) OUT=${2:-}; shift ;;
    *) BADARG=$1 ;;
  esac
  if [ $# -gt 0 ]; then shift; fi
done
# FIRST, before any check that can exit: a failed (re)build of any kind --
# a typo'd --gate-dir, a wrong --bundle, an unknown argument -- never leaves
# an older verified wheel in --out under a publishable name.
[ -n "$OUT" ] || { echo "ERROR: --out needs a directory" >&2; usage; }
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd -P)
rm -f "$OUT"/*.whl "$OUT"/*.whl.UNVERIFIED "$OUT/verify-wheel.json" \
      "$OUT/verify-wheel.UNVERIFIED.json"
[ -z "$BADARG" ] || { echo "ERROR: unknown argument: $BADARG" >&2; usage; }
[ -n "$BUNDLE" ] || { echo "ERROR: --bundle is required (the frozen bundle the gate measured)" >&2; usage; }
[ -n "$GATE" ] || { echo "ERROR: --gate-dir is required (the gate whose plugin.txt names the identity)" >&2; usage; }
[ -f "$BUNDLE" ] && BUNDLE=$(dirname "$BUNDLE")
BUNDLE=$(cd "$BUNDLE" && pwd -P)
DYLIB=$BUNDLE/libmetal_pjrt_native.dylib
for f in "$DYLIB" "$BUNDLE/MANIFEST" "$BUNDLE/mlx/lib/libmlx_metaljax.dylib" \
         "$BUNDLE/mlx/lib/libjaccl_metaljax.dylib" "$BUNDLE/mlx/lib/mlx.metallib" \
         "$BUNDLE/mlx/VENDOR_STAMP" "$GATE/plugin.txt"; do
  [ -e "$f" ] || { echo "ERROR: $f is missing -- not a frozen bundle / gate directory" >&2; exit 2; }
done

VERSION=$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$ROOT/src/metaljax/__init__.py" | head -1)
echo "building wheel: version $VERSION from $ROOT"
echo "  bundle $BUNDLE"
echo "  gate   $GATE"

BUILD=$(mktemp -d "${TMPDIR:-/tmp}/mj-wheel.XXXXXX")
W=""
finish() {
  local rc=$?
  # anything still in the build directory never passed verify-wheel
  if [ -n "$W" ] && [ -f "$W" ]; then
    mv -f "$W" "$OUT/$(basename "$W").UNVERIFIED"
    echo "NOT VERIFIED: left as $OUT/$(basename "$W").UNVERIFIED (not a release artifact)" >&2
    [ -f "$BUILD/verify-wheel.json" ] && mv -f "$BUILD/verify-wheel.json" "$OUT/verify-wheel.UNVERIFIED.json"
    [ $rc -eq 0 ] && rc=1
  fi
  rm -rf "$BUILD"
  exit $rc
}
trap finish EXIT
( cd "$ROOT" && METALJAX_NATIVE_DYLIB="$DYLIB" \
    METALJAX_VENDORED_MLX="$BUNDLE/mlx" \
    uv build --wheel --out-dir "$BUILD" )

N=$(find "$BUILD" -maxdepth 1 -name '*.whl' | wc -l | tr -d ' ')
[ "$N" = 1 ] || { echo "FAIL: the build produced $N wheels" >&2; exit 1; }
W=$(find "$BUILD" -maxdepth 1 -name '*.whl')
echo "--- built $W"
echo "size: $(stat -f %z "$W") B  ($(du -h "$W" | cut -f1))"
shasum -a 256 "$W"
echo "--- wheel contents"
unzip -l "$W" | sed -n '1,40p'
echo "--- Stage 1 modules in the wheel (want: none)"
if unzip -l "$W" | grep -E "metaljax/(engine|interpreter|tape|msl_scan|qmm|moe|sdpa|dtypes|_ir|compile_options|diagnostics)\.py|metaljax/ops/"; then
  echo "FAIL: Stage 1 modules present"
  exit 1
fi
echo "none -- clean"
echo "--- the wheel vs the gated bundle and the gate's identity"
if ! "$PY" "$ROOT/scripts/release/plugin_identity.py" verify-wheel "$W" \
      --bundle "$BUNDLE" --gate-dir "$GATE" --json "$BUILD/verify-wheel.json"; then
  echo "FAIL: the wheel does not carry the gated bytes"
  exit 1
fi
# verified: only now does it get a publishable name in --out
FINAL=$OUT/$(basename "$W")
mv -f "$BUILD/verify-wheel.json" "$OUT/verify-wheel.json"
mv -f "$W" "$FINAL"
W=""
echo "verified -- $FINAL"
echo "sha256 $(shasum -a 256 "$FINAL" | cut -d' ' -f1) (= verify-wheel.json wheel_sha256; the upload steps check it)"
echo "WHEEL_VERIFIED $FINAL"
