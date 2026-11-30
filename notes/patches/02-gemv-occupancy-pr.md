# Branch `fix-0.32.5/gemv-occupancy` -- RE-DONE on top of upstream #4850 (b835fb31)

Old: `fix-0.32.4/gemv-occupancy` (patch 02, head 301dd0d9d). New head: b971d0673 on v0.32.5 (cfc675e9). Patch: `02-gemv-occupancy.patch`.

## Port to v0.32.5

#4850 rewrote the same tile choice in `gemv_axbpy`: it moved `tn = out_vector_len < tn ? 1 : tn` to the top and added a `few_simdgroups` test (`tn == 4 && K >= 256 && batch * ceildiv(N, (large_mat ? 8 : 4) * tn) < 128`) that, when it fires, keeps sm = 8, sn = 4 and picks bn = 2/bm = 4 (N < 1024) or bn = 8 (large_mat). The floor is re-inserted unchanged AFTER #4850's choice, just before `n_out_per_tgp`: it only ever acts on the sn = 8 branch, which #4850 never takes when it fires. Commit message: one paragraph on #4850 added.

## Does it still do what it says? (read off the v0.32.5 code)

Read off the code (v0.32.5 matmul.cpp:1240-1300 with the patch): for the measured shape M=1, K=8192, N=5376 bf16, #4850 gives ceildiv(5376, 32) = 168 >= 128, so it still picks sm=4, sn=8, bn=16 = 512 outputs per threadgroup = 11 threadgroups, the cliff; the floor takes it to sn=4, sm=8 (256 per threadgroup, 21 threadgroups) as before. With K >= 8192, #4850 now owns 2048 <= N <= 4064 (bn=8: 128 outputs per threadgroup, 16-32 threadgroups, more than the floor gave there); the floor still decides 4065 <= N <= 15872. The kernel the floor selects (bm1 bn16 sm8 sn4 tm4 tn4) is instantiated (kernels/gemv.metal:84). Unlike #4850, the floor does not multiply by the batch count (as shipped). Inference, not a measurement.

## Planned check (written before the build)

DONE 2026-11-30 (probes/gemv_occ2.py, out/gemv_occ2-table.txt; vanilla v0.32.5 vs vendor/0.32.5, best of 30, a shared machine so indicative, identical-kernel cells vary up to 2x): bf16 M=1 K=8192 N=5376 0.570 -> 0.432 ms, N=8192 0.491 -> 0.364, K=14336 N=4096 0.652 -> 0.458, N=7936 0.739 -> 0.549; across the floor's band (K >= 8192, 4065 <= N <= 8192, M=1) the fork is 1.1-1.5x faster in bf16 and f32; no consistent change at N <= 4064 (#4850's tile) or N >= 15872; M=4 unchanged. Review F3: for 4065 <= N <= 7936 the floor leaves 16..31 threadgroups (it halves sn once, bn stays 16, bn = 8 is instantiated but not tried); kept as shipped (lead decision Q2), stated in the code comment and the message. Originally planned: `mlxrebase/probes/gemv_occ.py` in three arms: vanilla v0.32.5 (#4850 alone), the branch alone, vendor/0.32.5; at least M=1 bf16 K in {8191, 8192}, N in {2048, 3072, 4096, 4097, 5376, 8192, 15872, 16384}; then models.md rows 2 (gemma4-12B, the row the note measured) and 1. Decision: whether the floor should count batch * threadgroups like #4850 (question in README).

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

build ok; gemv_occ2 (vanilla v0.32.5 vs fork, indicative): bf16/f32 M=1 K>=8192 4065<=N<=8192 1.1-1.5x faster, no change elsewhere (probes/out/gemv_occ2-table.txt); floor leaves 16..31 tg for 4065..7936 (review F3), kept (Q2)

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/gemv-occupancy` — carried clean, re-measured against gemv_wide

Old: `fix/gemv-occupancy` (f228c4482, `notes/patches/mlx-gemv-occupancy.diff`).
Applies unchanged to `gemv_axbpy` on v0.32.4. Upstream #3888 (v0.32.1) added
`gemv_wide` for fp16/bf16 matmuls of a few rows; whether it takes the shapes
this floor was for is measured by `probes/gemv_occ.py` (vanilla vs fork, see
`probes/gemv_occ-*.out` and the summary). The original commit carries a
"Claude Fable 5" trailer; the re-cut appends the Opus 5.5 trailer.
