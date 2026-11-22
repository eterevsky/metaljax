# Branch `fix-0.32.4/temporary-fence-tracking` — carried clean

Old: `fix/temporary-fence-tracking` (72729f3ef, patch 0002, `notes/patches/
fix-temporary-fence-tracking-pr.md`, `notes/mlx-patch-diagnosis.md`). Still
needed: the `end_encoding` temporaries-erase loop it patches is unchanged in
v0.32.4 (device.cpp:461-465) and on upstream main. Its companion #4099
(36a9cf468) is upstream since v0.32.1 and dropped. Message unchanged plus the
Claude trailer (the original lacked it).

In the integration branch it merges with 04's in-flight wait and #4689's
`wait_in_flight` block without conflict; the composed `end_encoding` keeps the
temporaries loop inside the lock (this fix), then input waits, then #4689's
walk, then the donation wait.

Validation: `notes/data/mlx-cbuf-repro/repro_c.py` and repro_a/b (probe
table); the 8B canary and row-11 overlap battery are model-sized -> gate phase.
