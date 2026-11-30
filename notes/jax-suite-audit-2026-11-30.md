# jax-suite audit after 0.12.0: upstream patches and disabled tests

2026-11-30. This report covers Oleg's task (2), "Send upstream patches to exclude metal from the
most uncontroversially non-applicable tests, like those with multi-gpu", and task (3), "Do an
audit of the disabled tests and potentially enable those that make sense". It combines four part
reports, each corrected by a checker. Where a checker corrected a claim, the correction is used
here. No part is missing.

| part | report | check |
|---|---|---|
| the 161 expected failures | `expected-failures.md` / `.tsv` | `expected-failures.check.md` |
| the 7,097 skipped jax tests | `skipped-tests.md` / `.tsv` / `skipped-ids.tsv` | `skipped-tests.check.md` |
| metaljax's own disabled tests and exclusions | `own-disabled.md` / `.tsv` | `own-disabled.check.md` |
| what upstream accepts, and whether the code is still there | `upstream-landscape.md` | `upstream-landscape.check.md` |

All files are in this directory. Each number below carries a tag for its part report:
**[EF]** expected failures, **[SK]** skipped tests, **[OD]** own disabled, **[UL]** upstream
landscape. A tag ending in **c** means the checker of that part. Where this report adds part
numbers together, it shows the sum. The audit changed nothing in the repository (with one
exception, in section 5).

## Conclusions

1. **The owner's example has no target.** No multi-device ("multi-gpu") test is on the
   expected-failure list today [EF, EFc c4].
   - The only `pmap`-named entries are two compilation-cache harness errors.
   - The multi-device tests already skip on one device, through upstream's own `create_mesh` and
     `device_count()` gates. In the 2026-11-11 census, 1,460 tests that CPU passes are skipped on
     Metal for this reason [SK]. They are among the 7,097 skips, not the 161 failures, so no
     upstream patch is needed to exclude them.
2. **Four upstream patches are sound and platform-neutral.** None of them names "metal", and
   together they retire 84 of the 161 entries (34 + 5 + 1 + 44) [UL, ULc C14]:
   - the compilation-cache setUp leak (34);
   - export_test skips (5);
   - buffer_callback gating (1);
   - export harnesses run on the default device (44).

   Add the shape_poly stale-expectation cleanup (4), and the platform-neutral set is 88.
   **Send the compilation-cache fix first.** It is a real bug that any out-of-tree backend hits,
   jax's own `neuron` included. Its code is unchanged on main, and no issue or PR about it exists.
3. **Do not send** the finite-difference tolerance change (P7), the f64 capability mechanism
   (P8, at least not before the others land), or any core list that names `metal`.
4. **Enable about 1,142 forced passes locally**, not upstream. They are behind upstream's
   CPU/GPU allow-lists. Run them as a committed id list with the existing cpu-tag force plugin,
   and record them in their own baseline columns.
   - The forced evidence is from the 2026-11-11 binary. The re-run on the release binary is
     prepared (1,353 ids) but was not run [SK 4.4].
   - Of the ENABLE set, 33 tests run on the CPU backend and add no Metal coverage [SKc E2].
5. **Five real gaps hide 113 skipped tests:** DLPack export 31, persistent compilation cache 32,
   buffer_callback 27, spsolve 13, geqp3 10 [SK]. Fix them, then enable the tests.
6. **None of metaljax's own 140 xfails is stale** (0 of 140 pass with `--runxfail` on the
   release binary) [OD, ODc C2].

## 1. Upstream patch candidates, least to most controversial

Grades: **A** harness bug fix for any backend; **B** platform-neutral skip or tolerance;
**C** names metal or needs a new concept upstream; **D** not for upstream.

The P numbers are [EF]'s patch ids, and A.1 to A.4 and tier B are [UL]'s. The patched copies,
`patches.diff` and the runs (`runs/m-*`, `runs/c-*`, `runs/orig_*`, `runs/patched_*`) were all
made on the release binary. Every candidate below was searched on GitHub: 12 anonymous searches
[UL 4] and 4 more [ULc C17], covering issue and PR titles and bodies only. **None found an
existing issue or PR for any candidate.**

| # | title a maintainer would recognise | upstream files | change | retires on our side | grade | unchanged on main 0321d61? |
|---|---|---|---|---|---|---|
| 1 | Fix compilation_cache_test leaking the in-memory cache when setUp skips (P4 / A.1) | `tests/compilation_cache_test.py` | In `CompilationCacheTest.setUp`, test the platform and raise SkipTest *before* `super().setUp()` swaps `cc._cache` (or restore the cache in the skip path). | 34: the 33 `ERROR CompilationCacheTest::*` nodes and `CompilationCacheDisabledTest::test_jit`. On Metal: 3 passed / 33 skipped / 0 errors, against 1 failed / 33 errors unpatched. CPU unchanged at 35 / 1, measured both ways [UL 6, ULc C7]. | A | Yes. setUp is identical at the pin, 0.12.1 and main [UL 2, ULc C6], and the hunk applies to main [EFc 1]. Main adds a test of this class, so a pin move gains one more ERROR node unless this lands (from the code, not run) [UL 2]. |
| 2 | export_test: skip multi-platform tests when the current device is not an export target (P2 / A.2) | `tests/export_test.py` | Turn the two "not on GPU" skips into "not in the exported platforms", and add the same skip to the two tests that have none. This copies the file's own `test_multi_platform_with_donation` skip. | 5: `test_multi_platform_and_poly`, `test_ordered_effects_multi_platform_and_poly_v_9` / `_v_10`, `test_multi_platform_nested_inside_single_platform_export` and `test_multi_platform_mlir_lower_fun_with_platform_specific_primitives` (KeyError 'metal'). They skip on Metal. CPU unchanged at 218 / 43 for the three small files [EF]. | B ([EF]); tier A ([UL]) | Yes. The 4 bodies are AST-identical at all three revisions [ULc C8]. |
| 3 | export_harnesses_multi_platform_test: run each device's calls on that device (P1 / A.4) | `tests/export_harnesses_multi_platform_test.py` | Wrap the native and exported calls in `with jax.default_device(device):`, so harnesses with no array argument run on the device the loop is testing. | 44 `PrimitiveTest::test_prim_*` (iota 15, sign_special 10, random_randint 9, random_uniform 9, random_split 1). Metal: 3209 / 0 / 2285, against 3165 / 44 / 2285 [EF]. After the patch the 44 run on CPU only, so they add no Metal coverage [UL 5]. | A | **No.** Main (and 0.12.1) rewrote the native call. The hunk fails `patch --dry-run` on main and has to be re-made [EFc 1, ULc C9]. Not checked: whether `jax.default_device` governs main's `.trace().lower().compile()` path for zero-argument functions [ULc]. |
| 4 | shape_poly_test: drop the stale associative-scan expectation for jnp.insert / jnp.nonzero (P3 / tier B) | `tests/shape_poly_test.py` | Minimal: remove the 4 `expect_error=expect_error_associative_scan` arguments, the dead TPU override and the constant. Optional: drop "cpu" from the CPU/GPU skip. | 4: `test_harness_jnp_insert_insert_{constant,poly}` and `test_harness_jnp_nonzero_size_{constant,poly}`. Metal: 2440 / 0 / 113, against 2436 / 4 / 113, so the comparison really runs and passes. The optional half adds 9 CPU passes [EF]. | A ([EF], category "Metal right, expectation stale"); tier B ([UL]), because removing the skip needs maintainers' GPU/TPU runs | Yes [EF]. |
| 5 | buffer_callback_test: gate test_side_effect like its siblings (P6 / A.3) | `tests/buffer_callback_test.py` | `@jtu.run_on_devices("cpu","gpu")` on `test_side_effect` [EF], or skip in `setUp` every platform the lowering table lacks [UL]. | 1: `BufferCallbackTest::test_side_effect`. Metal 51 skipped; CPU 28 passed / 23 skipped [UL 6]. | [UL] tier A; [EF] grades the *entry* D, a metaljax gap | Yes (one trailing blank line differs) [UL 2]. |
| 6 | logging_test: do not expect backend-discovery INFO lines when JAX_PLATFORMS is set (P5) | `tests/logging_test.py` | `skipTest` in the two subprocess INFO tests when `JAX_PLATFORMS` is set. | 2: `test_subprocess_stderr_info_logging` and `_debug_logging`. | B ([EF]); D, "ours, a runner issue" ([UL]) | Yes, the file is identical. |
| 7 | testScanGrad: f32 finite-difference tolerance (P7) | `tests/lax_control_flow_test.py` | Use atol 5e-2 (TPU's value) whenever x64 is off. | 1: `testScanGrad_jit_scan=False_jit_f=False_impl=unroll0`. Metal and CPU both pass 20 / 20 patched [EF]. | **C** ([EFc 6]; [EF] said B) | Yes, the body is unchanged. |
| 8 | A "device has no float64" signal for tests (P8) | `jax/_src/test_util.py` plus test sites across 9 files | A backend-published capability (a device attribute, or a test flag) that `supported_dtypes()` and the tests consult. | 52 f64 entries: lobpcg 27, x64_context 13, api 4, checkify 2, lax_autodiff 2, and dtypes, lax_numpy, nn_test and pickle 1 each. | C | x64_context and lobpcg are identical at all three revisions; `supported_dtypes()` is unchanged [UL]. |
| 9 | Name `metal` in core platform lists: donation, compilation_cache, buffer_callback table ([UL] tier C) | `jax/_src/interpreters/mlir.py`, `compilation_cache.py`, `buffer_callback.py` | Add `metal`, as PR #23741 did for `neuron`. | Nothing on the list directly. It would replace the loader's donation monkeypatch. | C | n/a |

Why rows 3 to 9 are not as clean as rows 1 and 2:

- **Row 3 changes behaviour on upstream's accelerator CI.** Upstream's TPU CI sets
  `JAX_PLATFORMS=tpu,cpu` (`ci/run_pytest_tpu.sh:48`), and CUDA CI sets none. So today the
  "cpu" iteration of a zero-argument harness runs on the accelerator, and after the patch it runs
  on CPU. The risk is low, but this is a fix with a behaviour change, not a no-op, and it needs
  the maintainers' pull-ready GPU/TPU runs [ULc].
- **Row 4's stated justification is wrong. Use this one in the PR instead** [EFc c7, ULc C11]:
  - The error message *does* still exist: `jax/_src/lax/control_flow/loops.py:3024-3026` at the
    pin and :3038-3040 on main. The string is split over two literals, so a grep misses it.
  - It is still reachable, through the JVP of cumprod/cummin/cummax/cumlogsumexp and through
    `lax.associative_scan` over a symbolic axis.
  - What is stale: cumulative reductions now lower through `cumred_reduce_window_impl` on every
    platform, and jnp.insert and jnp.nonzero do not differentiate, so these 4 harnesses never
    reach `associative_scan`. The skip comment and the `config.py:1076-1086` help text are out of
    date too.
  - The minimal half changes nothing for any in-tree platform. Pitch it as dead-code removal that
    helps out-of-tree backends.
  - The checker re-ran the CPU probe today: all 4 export and match native [ULc C11].
- **Row 5 is only for upstream if buffer_callback is out of scope for metaljax.** If it is in
  scope, implementing it is the fix, and it also enables 27 skipped tests (section 2).
- **Row 6 would change CPU results.**
  - Under `JAX_PLATFORMS=cpu`, CPU's two failures would become skips. That was never measured on
    CPU [EFc 3].
  - The "7 of 7 pass with JAX_PLATFORMS unset" run was a CPU-default run, not a Metal run: the
    plugin registers at priority -1 [EFc c10].
  - Upstream already handles TPU by name (`skip_on_devices("tpu")`). [UL] reads it as our runner
    issue, which fits.
- **Row 7 is too broad.** It raises atol 50x (1e-3 to 5e-2) for every x64-off run on every
  platform. Metal fails only on the rtol term against a near-zero finite-difference value. A
  narrower change, such as the FD epsilon or a tolerance tied to the FD magnitude, has a better
  chance [EFc 6]. These numbers come from the 2026-11-11 triage, not the release binary.
- **Row 8 is a mechanism, not a fix.**
  - It needs 17 test sites by [EF]'s own enumeration. It needs only 10 if x64_context gets a
    class-level skip, and that would also skip its 10 passing tests [EFc 8].
  - The plugin's device attribute map exists but is never populated, and nobody tested that an
    attribute reaches Python [EFc c13].
  - None of the 52 is generated from `supported_dtypes()`; each hard-codes float64 [EF].
- **Row 9 runs against upstream's stated position.** `docs/about.md:115-123` names Apple's Metal
  plugin and says third parties support new platforms "without requiring changes in the JAX core"
  [ULc C5]. Adding `metal` to the compilation-cache list would also need executable
  serialization, which the plugin lacks (that it lacks it was not checked [UL]; [EF] says the
  plugin implements none).

**A seventh candidate, not established.** At `export_harnesses_multi_platform_test.py:86` (pin
and main), the export harnesses skip when `enable_xla` is True, while the message talks about
False [SKc E4].
- The condition skips 2,247 tests on every backend.
- Of the 429 named `enable_xla_True` ids, 172 have no running `False` twin.
- The scatter-style rest, about 1,800, was not checked.

If it is a bug, it costs coverage everywhere, which makes it a grade-A issue to file once
verified. It retires nothing on our list.

**How to send.** `docs/contributing.md` asks for an issue or discussion first for any proposal not
tied to a "contributions welcome" issue, and on its text that covers tier A too. Every merged
test-only precedent since 2026-10-01 came from a hardware-vendor team or a maintainer [ULc C16].

The AI policy forbids an agent that autonomously writes and submits PRs. Submitters must be able to
explain the code. The guide also asks contributors to "avoid sending very large PRs, or sending
many PRs in quick succession" [UL 3]. So:
- prepare local commits and draft text;
- Oleg rewrites the text in his own words;
- send one concern per PR, a few at a time;
- run `pre-commit` and the file under both x64 settings.

**First:** row 1, either alone or behind a single issue that describes rows 1 to 4. **Then** rows 2
and 3, with row 3 rebased onto main. Row 4 goes as a cleanup, with the corrected justification.
**Do not send** rows 7, 8 (before rows 1 to 4 land) or 9. Send row 5 only if buffer_callback is
ruled out of scope, and row 6 only if Oleg prefers it to the local fix.

## 2. Disabled tests worth enabling, ranked by value

The forced runs below were made on `frozen-j012-merge12-0a7110e4` on 2026-11-11, **not the
release binary**. The release-binary re-run (`run_forced_release.sh`, 1,353 ids in `ids/`) was
refused by the permission check and was not run [SK 4.4, SKc].

### Enable now

| group | tests | forced result | mechanism | cost / caveat |
|---|---:|---|---|---|
| Upstream device allow-lists, run on CPU, pass forced: control-flow, jit and shard_map forwarding sweeps (lax_control_flow 479, api 124, shard_map 62 = 665 passes [SKc C10]); linalg eig/schur/sqrtm/hessenberg/tridiagonal 180; python_callback 179 + debugger 14; mutable_array 31; nn 25; shape_poly eig/schur 22; scheduling_groups 6; lax_numpy 5; hijax 1; debugging_primitives 1; string_array 7 | 1,142 | all passed [SK, SKc C6] | **Local (mechanism A):** a committed id list run by `run_jax_tests.py` as a second pass with the 15-line `force_cpu_tag.py`. Record it in its own baseline columns and whitelist class, so `jax_suite_diff.py` flags COVERAGE LOST and NEW. Keep it beside the headline 29,582 / 126 / 7,097, never folded into it [SK 4.2]. | Forced files ran 0.03-17 s each, linalg 139 s (2026-11-11). The cpu tag also flips `test_device_matches(["cpu"])` branches inside a forced test, so keep the pass scoped to listed ids. The list is rebuilt at each pin move: main has more gate calls than the pin in 7 affected files [SKc C11]. string_array's 7 run on the CPU device [SKc E2]. |
| DLPack import | 37 | all passed | the same id list | Only 11 touch Metal: testNumpyToJax x10 and testJaxToNumpyAsarrayToJax. The other 26 land on the CPU device [SKc E2]. Enable the 11, or label the 26 as CPU-backend. |
| metaljax-side cleanups | `test_f64_policy` 4 tests behind a dead `METALJAX_F64=downcast` skipif (S10); coexist_test into the gate (P06) | All 4 coexist cases passed on 07ccf7b6, but in two venvs [ODc 4] | Delete the skipif: the plugin ignores the variable, and setting it would hide 4 passing tests [ODc C6]. Run coexist_test in both venvs, or make a skipped carrier fail, because the script exits 0 with "all coexistence checks passed" when one is skipped [ODc 4]. | small |

[SK]'s ENABLE total is 1,179 (1,142 + 37). Excluding the 33 CPU-backend tests (26 DLPack + 7
string_array) [SKc E2], the Metal coverage gained is 1,179 - 33 = 1,146.

The 7 forced failures should be left off the list, or listed as expected failures with reasons:
api `test_jit_forwarding_correctness` 49/50/113/114 and shard_map `test_forwarding_correctness`
49/50 (finite-difference tolerance), and linalg `testRsf2csfBroadcast0` (ill-posed input) [SK].

### Enable after installing a dependency (owner's decision)

| group | tests | evidence | effect |
|---|---:|---|---|
| `hypothesis` → `state_test.py`, `hypothesis_test_util_test.py` | 174 + 9 | 2026-11-11, not the release binary: Metal 173 passed + 1 failed (`StateHypothesisTest::test_set_vmap`, duplicate-index scatter-set) and 2 passed / 7 skipped; CPU 174/174 [SK, SKc C14] | Retires 2 of the 35 ERROR nodes and adds 1 expected failure. Release binary: not checked. |
| `mpmath>=1.4.1` (jax's own `test-requirements.txt:8`; venv has 1.3.0) | 9 expected failures (`lax_test::FunctionAccuracyTest::testSuccessOnComplexPlane_*_complex64`) | CPU fails in this venv too [EF]: identically for 5, "in the same region" for 4 [EFc 9] | Metal outcome with 1.4.1 not checked. |
| optional packages: cloudpickle 39, TensorFlow 34, PIL 10, portpicker 11, xprof 1, numpy-dispatch 1, frozendict 1 (CuPy 20 is CUDA-only) | 117 incl. CuPy | CPU skips them too; none installed [SK 7] | Whether they pass on Metal: not checked. |

### Fix a gap first

| gap | tests | where the fix lives |
|---|---:|---|
| persistent compilation cache | 32 skipped (+ the 34 list entries that row 1 retires by skipping) | plugin: PJRT executable serialization. Today nothing is written, with no warning (gap note 4.1; that it writes nothing was not re-checked [SKc]) |
| DLPack export | 31 | jaxlib's `__dlpack__` device list + plugin support |
| buffer_callback | 27 skipped + 1 on the list | [SK]: jax's lowering list + plugin FFI buffer callbacks; [EF]: a metal lowering for `buffer_callback_p` registered by the loader, like the other callbacks. The two parts disagree on whether jax must change. |
| sparse `spsolve` | 13 | loader: a host lowering. Feasibility is the gap note's claim, not re-verified. |
| QR with column pivoting (`geqp3`) | 10 | loader/plugin: Accelerate `sgeqp3`. Gap note's claim, not re-verified. |
| list entries that are metaljax gaps | XlaTransform 4, bf16 subnormals 1 (`testSpacingSubnormals0`), custom-call coverage 1 | XlaTransform: implement the PJRT extension. Custom-call coverage: the metaljax loader causes it by adding 11 names to jax's private `_CUSTOM_CALL_TARGETS_GUARANTEED_STABLE`. Stock jax on CPU would pass. No metaljax-side alternative was worked out [EFc 5]. |
| own: plain `stablehlo.dot` (X18) | 1 | lower as dot_general, probably tens of lines [OD] |
| own: AUTO layouts (X16) | 5 | refit `AutoResultOrders`. Real but low priority, since no workload uses AUTO layouts [OD, ODc 3] |
| own: `--nocache_test_results` in the gate's bazel step (P10) | 4 of 8 bazel tests came from cache in rc2 | `rc_gate_run.sh` [OD] |
| tests/numerics | log_test: Metal 0 passed / 9 failed / 7 errors (65,536 samples, x64 off; CPU 6 / 3 / 7) | Fix the environment first (mpmath with log2; a numpy/ml_dtypes pair whose finfo knows bf16), then run it as an accuracy report, not a gate. Metal's log f32 reaches 2.03 ULP, above CPU's bound of 1.5 and GPU's 1.0 (sampled) [SK 6]. |

The corrected split of the 140 own xfails is **KEEP 66, DECIDE 68, FIX FIRST 6** [ODc C5]:
- X13 (9 tests) is a perf-costing fix that needs sign-off, so it moves from FIX FIRST to DECIDE.
- `test_f4_nan_read_on_device_is_cpus_zero` moves out of X15 "flush" into DECIDE/FIX. Metal reads
  0x7fc00000 where CPU gives 0x80000000, which is an f16-storage NaN leak, not a flush.

### Keep disabled (not applicable)

| group | tests | why |
|---|---:|---|
| needs more than one device | 1,460 | one device; cannot be tried [SK] |
| needs more devices once forced (debugger 1, python_callback 5, pjit 7, shard_map 2), and debugging_primitives (hand-written `device_under_test()` check, then 2+ devices) | 15 + 6 | [SK, SKc C6] |
| Python buffer protocol | 12 | jaxlib: CPU buffers only |
| apply to no non-CPU backend (CPU LAPACK FFI artifacts, `platform_index`, PJRT C API) | 51 | [SK] |
| f64 (x64_context:66) | 2 | policy |
| skipped on CPU too (harness parameters 2,291, not device-related 767, accelerator-only 698, dtype/x64 169, optional deps 117, device count 132, other 78) | 4,252 | not Metal gaps [SK 7] |
| mosaic, multiprocess, thunky, filecheck | excluded subdirectories | CUDA-only, multi-process, GPU-only, lit tests [SK 6] |
| own xfails KEEP | 66 | recorded decisions (the NaN exception X01-X05 53, subnormal flush 5, the zero-sign tie, XLA:CPU artifacts, the CPU-only donation rule) [OD, ODc] |

## 3. What remains on the expected-failure list whatever upstream accepts

[EF] says that if P1 to P5 and P7 all land and the pin moves past them, 90 entries leave and 71
stay.

The 71, by reason [EF; reach corrected by EFc 4]:

| reason | entries | how it can leave |
|---|---:|---|
| f64 policy | 52 | only if an upstream mechanism like P8 lands, or never: it is Oleg's policy |
| environment: mpmath 9, hypothesis 2 | 11 | a local install, then re-measure |
| metaljax gaps: buffer_callback 1, XlaTransform 4, bf16 subnormals 1 | 6 | local work [EFc 4: these are within local reach, contrary to EF's "60 out of local reach"] |
| custom-call coverage | 1 | caused by our loader [EFc 5]; no alternative worked out |
| XLA HLO inliner (`api_test::test_inline_optimized_hlo`) | 1 | wontfix since 2026-07-31: metaljax has no XLA HLO pipeline |

If, as section 1 recommends, P5 (logging, 2) and P7 (scanGrad, 1) are not sent, those 3 stay as
well unless fixed locally. If P6 (buffer_callback) is not sent, its entry is already among the 6
gaps above.

Everything that upstream fixes on main reaches us only when the pin moves to a jax release that
contains it.

## 4. Decisions that are Oleg's

1. **Route.** Open one GitHub issue describing rows 1 to 4 first, as `contributing.md` asks, or
   send PR row 1 directly? *Recommendation:* one issue, then row 1's PR. Oleg writes the text in
   his own words, per the AI policy.
2. **buffer_callback.** Is it in scope for metaljax, or ruled out? *Recommendation:* in scope (it
   would enable 27 skipped tests and retire 1 entry). Then do not send row 5.
3. **Forced pass (mechanism A).** Adopt the committed id list with its own baseline columns, after
   re-running the 1,353 ids on the release binary? *Recommendation:* yes. Enable the 1,142
   device-gate passes (labelling string_array's 7 as CPU-backend) and the 11 DLPack imports that
   touch Metal. Leave the 26 CPU-landing DLPack tests and the 7 forced failures off, or label
   them.
4. **Installs in the gate venv.** Install `hypothesis` and `mpmath>=1.4.1` (both are in jax's own
   test requirements), plus a numpy/ml_dtypes pair for tests/numerics? *Recommendation:* yes, then
   re-measure. The campaign log's reading of Oleg's "Ok." about hypothesis as consent is
   unconfirmed [SKc E5].
5. **Optional packages** (cloudpickle, PIL, portpicker, TensorFlow; 117 tests with CuPy):
   *Recommendation:* cloudpickle and PIL only, which [SK] calls small and pure, and measure.
6. **P5 logging_test.** Upstream, or local? *Recommendation:* local. Keep the 2 as expected
   failures, or run that file with `JAX_PLATFORMS` unset, knowing the default device is then CPU.
7. **P7 and P8.** *Recommendation:* send neither now. P7 only in a narrower form; P8 as an issue
   after rows 1 to 4 land.
8. **The enable_xla skip.** Verify the suspected inverted condition (2,247 skips on every backend)
   and file it upstream if real? *Recommendation:* yes, as a separate small investigation.
9. **Pallas.** Gate the 471 trace-level passes with a whitelisted class of 64, or leave Pallas out?
   *Recommendation:* leave it out until there is a Metal Pallas lowering. The passes are not Metal
   device coverage [SK 6].
10. **The numerics accuracy report.** Run tests/numerics as a local ULP report? Metal's log f32 at
    2.03 ULP exceeds CPU's and GPU's bounds. *Recommendation:* yes, after the environment fix.
11. **Own xfail decisions** [OD 2, ODc]:
    - X06 uint1 (14): accept, and report upstream.
    - X07 subnormal-divisor folds (5).
    - X08 ragged deviation 2 (2).
    - X09 unit-window declines (28).
    - X10 non-identity-init rewrites (9): does decision (d) of 2026-11-03 cover all 9?
    - X13 NaN-in-window max-pool gradients (9): the exact fix costs up to 2.0x / 1.53x time and
      2.4-3.2x peak memory.
    - The f4 NaN-storage test (1).

    *Recommendation:* accept X06-X10 as recorded differences. Decide X13 against its cost. Treat
    the f4 NaN test as a probable Metal-side wrong value to fix.
12. **Gate policy items** [OD, ODc]:
    - R02: drop `llama31-8b-bf16` from `DEFAULT_TOKEN_KNOWN`. It agreed with CPU over 64 tokens in
      the last 6 gates, but its 2026-08-05 divergence was never explained, and the row-10 fold fix
      could flip a tie.
    - R05: seeding texmo's model draw would hide the db08 worst=inf case. Rerun-and-report is
      safer.
    - R01: row 20, restore or retire.
    - R08: which dropped comparators and sweeps come back.

    *Recommendation:* defer R02 until after the fold fix; keep rerun-and-report for R05.

## 5. What this audit did not establish

- **Release-binary forced results.** Every "passed when forced" is from 2026-11-11
  (`frozen-j012-merge12-0a7110e4`). The prepared re-run was not run [SK 4.4].
- **GPU and TPU behaviour** of every patch. Only CPU and Metal were run. Whether GPU still needs
  the shape_poly skip is not known.
- **The patches against main or 0.12.1 text.** P1 must be re-made, and the others were
  dry-run-applied to main only [EFc 1].
- **Unpatched CPU baselines.** None were run for P1 and P3 (compared only with the 2026-11-11
  census), none at all for P5, and none for the export_test, buffer_callback and harness selections
  in [UL] [EFc 3, ULc].
- **Installs.** Metal with mpmath >= 1.4.1, with hypothesis, or with the optional packages. No
  installs were allowed.
- **Metal under `JAX_ENABLE_X64=1`**, a mode upstream CI runs and our gate does not.
- **Capabilities, by code reading only or not at all:**
  - whether a plugin-published device attribute reaches Python through the C-API wrapper;
  - whether the plugin serializes executables;
  - whether jaxlib exposes a query for the XlaTransform extension;
  - whether the plugin handles 0.12.1's `stablehlo.exp2`/`log2`, `lax.fma` (StableHLO 1.24) and
    complex32 [ULc];
  - memory kinds (93 memories_test ids).
- **The enable_xla twins** of the scatter-style harnesses; `reduction_order_test` and the other
  files added since the pin.
- **Skip reasons.** 1,023 ids take their reasons from CPU, and 144 ids have no resolved gate line
  [SK].
- **Files outside tests/:** array_serialization, jax2tf, jaxlib tests and tools.
- **Upstream history before 2026-10-01** (the clone is shallow), so "never named an out-of-tree
  platform in tests" holds only for the history present. GitHub discussions and comments were not
  searched.
- **The bazel side.** Bazel tests, execute_test and ingest_test were not re-run (the gate's rc2
  logs are used), and neither were the mini's 23 skips [OD].
- **Material dated 2026-11-11** (the gap note, gap-1111 triage, FD numbers and hypothesis runs) is
  from that day's main binary, not the release binary, wherever it is cited.
- **Process fault, still open.** The [SK] numerics run wrote
  `/Users/oleg/metaljax/jax-v0.12.0.1/tests/numerics/__pycache__/numerics_test_util.cpython-314.pyc`
  into the read-only pinned tree: `python -I` ignores `PYTHONDONTWRITEBYTECODE` [SKc E1]. The file
  is still there (checked 2026-11-30). The main agent should delete that `__pycache__` and add `-B`
  to the launcher.
- **Stale line numbers in [OD].** The repository HEAD is 9bc67c9, not 9c007ff: scripts/ changed
  after the gate tree 27c6812, so [OD]'s scripts line numbers are 27c6812's. HEAD also adds
  `ACCEPTED_REGRESSION_ROWS` (10, 15) and `HELD_BASELINE` to model_gate_report.py [ODc C16].
