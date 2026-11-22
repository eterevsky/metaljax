# Branch `fix-0.32.4/command-buffer-error-persistence` — code SUPERSEDED, test kept

Old: encerr-bp `fix/command-buffer-error-persistence` (541fef368, 160 lines in
device.cpp/.h, event.cpp/.h). Upstream #3742 (06f154bc, v0.32.1) keeps a
failed command buffer's error in the stream's `Error` (atomic shared_ptr),
poisons the signaled events, and raises at the next encoder / synchronize --
the bug the fork fixed. **Evidence:** the fork test
`test_command_buffer_failure_is_not_dropped` PASSES on vanilla v0.32.4 on gpu
and cpu (`vanilla-probes/tcmdbuf-{gpu,cpu}.log`). Code dropped; the test is
kept as a test-only commit.

Residual semantic difference (not a failing test, recorded for Oleg): on
upstream the first `check()` consumes the error everywhere, whereas the fork
version kept raising from the poisoned events after the stream reported it.
On v0.32.4 the eval cleanup (#3675) also intercepts the scenario the test
builds, so the test may pass through its "nothing failed / nothing lost"
branch; 29's reporting change makes the failure surface from the eval itself.


## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_command_buffer_failure_is_not_dropped` | ok | ok | ok | ok |
