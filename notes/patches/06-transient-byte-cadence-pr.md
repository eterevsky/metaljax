# Branch `fix-0.32.5/transient-byte-cadence` -- RE-DONE on the config module (#4647, a5f79fdd)

Old: `fix-0.32.4/transient-byte-cadence` (patch 06, head c848cfe56). New head: f1b262603 on v0.32.5 (cfc675e9). Patch: `06-transient-byte-cadence.patch`.

## Port to v0.32.5

`env::max_mb_transient_only()` is now `static const bool transient_only = config::get("MLX_MAX_MB_TRANSIENT_ONLY", 0) != 0;` next to upstream's other budget getters in mlx/utils.h: read ONCE, as the v0.32.4 function-local static was (the first port read it per call; review F2/F7: a 25-character key heap-allocates, and with fork 27 an unset name is looked up twice, on every GPU primitive); the `needs_commit` body is re-based onto upstream's new first three lines (`get_default_max_ops_mb_per_buffer()` then `env::max_*_per_buffer(default)`); the `register_output_array` accounting sits before upstream's NDEBUG block. New: the variable is documented in docs/src/usage/environment_variables.rst next to MLX_MAX_MB_PER_BUFFER, and the commit message says it goes through `config::get`.

## Does it still do what it says? (read off the v0.32.5 code)

Read: `set_input_array` still adds `a.data_size()` (elements, not bytes) per distinct input (device.cpp:381-383), `commit()` still resets the counters (617-619), so the note's NOTE on elements holds. The plugin sets the variable only under METALJAX_CBUF_BYTES=transient (metal_client.cc), before the first `needs_commit`. Default off: unchanged behaviour unless opted in.

## Planned check (written before the build)

Build (standalone and in vendor/0.32.5); with METALJAX_CBUF_BYTES=transient, row 10's command-buffer count per token (dispatch_stats) against the default arm; the cadence canary battery before anyone flips the default (unchanged rule).

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

build ok; switch now read once (static), docs entry; transient arm not run

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/transient-byte-cadence` — re-ported (mechanical), cut from the tag

Old: `fix/transient-byte-cadence` (03309193c, patch 0007, `notes/patches/
transient-byte-cadence-pr.md`). The only conflict was `mlx/utils.h`, where
#4211 added `residency_set_max_pct()` / `residency_debug()` at the same spot:
both kept. On v0.32.0 the branch sat on the donate stack; it has no real
dependency on it and is now cut from the tag.

`MLX_MAX_MB_TRANSIENT_ONLY` stays opt-in (default off). Upstream did not
change `MLX_MAX_MB_PER_BUFFER` / `MLX_MAX_OPS_PER_BUFFER` defaults
(device.cpp v0.32.4:638-640). Validation: builds standalone; MLX suite.
