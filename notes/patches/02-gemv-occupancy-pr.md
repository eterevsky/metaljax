# Branch `fix-0.32.4/gemv-occupancy` — carried clean, re-measured against gemv_wide

Old: `fix/gemv-occupancy` (f228c4482, `notes/patches/mlx-gemv-occupancy.diff`).
Applies unchanged to `gemv_axbpy` on v0.32.4. Upstream #3888 (v0.32.1) added
`gemv_wide` for fp16/bf16 matmuls of a few rows; whether it takes the shapes
this floor was for is measured by `probes/gemv_occ.py` (vanilla vs fork, see
`probes/gemv_occ-*.out` and the summary). The original commit carries a
"Claude Fable 5" trailer; the re-cut appends the Opus 5.5 trailer.
