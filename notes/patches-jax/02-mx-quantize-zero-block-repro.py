"""MX quantizer: all-zero 32-element blocks give NaN on CPU (jax 0.12.1).

Run with JAX_PLATFORMS=cpu.  Prints non-finite counts for
  (a) the quantizer alone: an all-zero block, a block with one zero element,
      and a block whose amax is tiny (scale code 0, but values non-zero);
  (b) jax.nn.scaled_dot_general in mxfp8 with one all-zero block;
  (c) the same in mxfp4.
"""
import sys
import numpy as np
import jax
import jax.numpy as jnp
from jax._src.cudnn.scaled_matmul_stablehlo import quantize

import jaxlib; print("jax", jax.__version__, "jaxlib", jaxlib.__version__,
      "devices", jax.devices(),
      "metal plugin imported:", any("metal" in m for m in sys.modules))

rng = np.random.default_rng(0)


def nonfinite(a):
  a = np.asarray(a, np.float32)
  return f"nan={int(np.isnan(a).sum())} inf={int(np.isinf(a).sum())} of {a.size}"


for mode in ("mxfp8", "mxfp4"):
  cfg = jax.nn.get_scaled_dot_general_config(mode)
  print(f"--- {mode}")
  # (a) quantizer alone.  Shape (1, 3, 32): one block per row.
  x = rng.standard_normal((1, 3, 32)).astype(np.float32)
  x[0, 0, :] = 0.0            # all-zero block
  x[0, 1, 7] = 0.0            # normal block with one zero element
  x[0, 2, :] *= np.float32(2.0**-120) / np.abs(x[0, 2]).max()  # tiny, normal: amax 2**-120
  q, s = jax.jit(lambda x: quantize(x, cfg))(x)
  qf = np.asarray(q.astype(jnp.float32))
  codes = np.asarray(s).view(np.uint8)
  for row, name in enumerate(("zero block", "one zero element", "tiny block (amax 2**-120)")):
    vals = np.unique(np.abs(qf[0, row]).astype(np.float32).view(np.uint32) | (np.signbit(qf[0, row]) << 31).astype(np.uint32))
    print(f"(a) quantize {name:26s}: q {nonfinite(qf[0, row])}  scale code {int(codes[0, row, 0])}"
          f"  distinct q bit patterns {len(vals)}" + (f" {[hex(v) for v in vals]}" if len(vals) <= 3 else ""))
  # (b)/(c) scaled_dot_general with one all-zero block in the lhs.
  a = rng.standard_normal((1, 8, 64)).astype(np.float32)
  a[0, 2, :32] = 0.0
  b = rng.standard_normal((1, 16, 64)).astype(np.float32)
  out = jax.jit(lambda a, b: jax.nn.scaled_dot_general(
      a, b, (([2], [2]), ([0], [0])), configs=[cfg] * 3,
      preferred_element_type=jnp.float32))(a, b)
  tag = 'b' if mode == 'mxfp8' else 'c'
  print(f"({tag}) scaled_dot_general, one zero block in lhs row 2: out {nonfinite(out)}")
  b[0, 5, 32:] = 0.0
  out = jax.jit(lambda a, b: jax.nn.scaled_dot_general(
      a, b, (([2], [2]), ([0], [0])), configs=[cfg] * 3,
      preferred_element_type=jnp.float32))(a, b)
  print(f"({tag}) ... and one in rhs row 5:                 out {nonfinite(out)}")
