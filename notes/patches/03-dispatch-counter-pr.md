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
