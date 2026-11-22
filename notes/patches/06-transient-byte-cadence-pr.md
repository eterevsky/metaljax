# Branch `fix-0.32.4/transient-byte-cadence` — re-ported (mechanical), cut from the tag

Old: `fix/transient-byte-cadence` (03309193c, patch 0007, `notes/patches/
transient-byte-cadence-pr.md`). The only conflict was `mlx/utils.h`, where
#4211 added `residency_set_max_pct()` / `residency_debug()` at the same spot:
both kept. On v0.32.0 the branch sat on the donate stack; it has no real
dependency on it and is now cut from the tag.

`MLX_MAX_MB_TRANSIENT_ONLY` stays opt-in (default off). Upstream did not
change `MLX_MAX_MB_PER_BUFFER` / `MLX_MAX_OPS_PER_BUFFER` defaults
(device.cpp v0.32.4:638-640). Validation: builds standalone; MLX suite.
