# Branch `fix-0.32.5/dispatch-counter` -- carried; the MLX_DISPATCH_TRACE switch re-ported to getenv/atoi (env::get_var removed by #4647; a config::get re-port aborted at exit)

Old: `fix-0.32.4/dispatch-counter` (patch 03, head 27c21b7f2). New head: 148e1789b on v0.32.5 (cfc675e9). Patch: `03-dispatch-counter.patch`.

## Port to v0.32.5

The patch applied textually, but its MLX_DISPATCH_TRACE switch used `env::get_var`, which #4647 (a5f79fdd) removed: the first fork build failed there (device.cpp:381). The first fix read it through `config::get` into the same static; the plugin's tests then showed child processes aborting at exit ('mutex lock failed: Invalid argument', 11 crash reports, all in config::get called from this commit's completion handler on Metal's completion queue): the first read can happen in a completion handler during process exit, after config's static storage is destroyed. Now getenv/atoi (what get_var did), once, into the function-local static: v0.32.4's behaviour and cost; one paragraph added to the message. 04 and 05 rebased onto the amended commit (no other change). #4956 (5c898944) added `is_nax_available` next to it in metal.h / no_metal.cpp.

## Does it still do what it says? (read off the v0.32.5 code)

The commit completion handler it extends is the same in v0.32.5 (device.cpp:574-620: error persistence, signal/wait events); the counter is a diagnostic and changes no kernel or ordering.

## Planned check (written before the build)

Build (standalone) + the plugin's dispatch-stats uses (11 sites) compile against it.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

FIRST BUILD FAILED: env::get_var removed by #4647; the config::get re-port then ABORTED test children at exit (mutex lock failed; config::get from the commit completion handler during static destruction); final: getenv/atoi static; SDK r3: tests/ 0 failed, no exit aborts

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/dispatch-counter` — the fork's diagnostic, re-ported (mechanical)

Old: `diag/dispatch-counter` (4a5d6dbf2, patch 0004, `notes/patches/diag-
dispatch-stats-pr.md`). Cut from the tag. The plugin calls
`mx::metal::dispatch_stats()` (runtime.cc, memory.cc, control.cc,
metal_executable.cc, retire_concurrent_test.cc), so it is carried.

## Port

Two hunks in `CommandEncoder::commit` conflicted with #4211 (residency-set
attach at commit) and #3742 (`mutable` completion handler, `Error`/`Event`
types): the accounting now follows the residency attach, and the handler
keeps `mutable` with the fork's extra captures. Re-derived from scratch and
compared with the q3 trial resolution (`trial/r2` 05caf389c): identical
`commit()` body.

## Upstream

Diagnostic API; an upstream PR is optional (Oleg's call, as before).

## Validation

Builds standalone; exercised by the plugin (dispatch counts in debug logs) at
the plugin stage.
