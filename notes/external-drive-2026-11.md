# metaljax on an external Thunderbolt drive: move plan

**Status 2026-11-03 (after the audit):** step 1 is done. The 32 orphan bazel output bases, the
audit's verified DELETE items and 99 stale frozen dylibs are deleted (internal free space 22 GiB ->
392 GiB). Comparator-only weights and log bulk are being archived to the NAS
(`/Volumes/all/metaljax`, `smb://unraid/all`; `MANIFEST.tsv`, `README.md` there), and each local copy
is removed only after its archive reads back verified. The audit records are in
`/Volumes/all/metaljax/audit-2026-11-03/`. The drive itself (Thunderbolt 5, 4 TB) is ordered.

Audited 2026-11-03 (read-only; nothing was moved, deleted, built or run on the GPU).
Internal disk during the audit: APFS, case-insensitive, FileVault off, Apple AP2048Z, 2 TB container.
Free space was 22 GiB at the start and 117 GiB at the end. Something else freed space while the audit ran.

## 0. Recommendation

**Move only `cache/` and leave a symlink behind:**
`/Users/oleg/metaljax/cache -> /Volumes/mj/metaljax/cache`.
Leave the ~10.1 GB code tree on the internal SSD.

`cache/` holds about 99 % of the bytes: 1.2 TB of the 1.21 TB tree (HF 879 G, kagglehub 108 G, bench ~240 G).
The rest of the tree is ~10.1 GB: llvm-project 6.4 G, .venv 1.1 G, mlx-src, xla/jax clones, worktrees, src, .git.

Moving only `cache/` keeps these unchanged and needs no repair:
- the Claude Code project key and memory (`~/.claude/projects/-Users-oleg-metaljax`)
- every bazel output base (they are keyed by workspace path)
- all 16 git worktree links
- the main `.venv` shebangs and editable `.pth`
- the 150 frozen dylibs whose rpath is `/Users/oleg/metaljax/src/metaljax/lib/mlx/lib`
- VS Code's workspace index

The build/test loop (bazel, execute_test, ingest_test synthetic, pytest, smoke_test, texmo_gate, the pinned jax suite) keeps internal-SSD small-file speed. It also still works when the drive is unplugged. Only model rows, bench venvs, frozen binaries and gate logs need the drive.

**Alternative: move the whole tree.** Use `/Users/oleg/metaljax -> /Volumes/mj/metaljax`. Every absolute path still resolves. Its costs are in section 1.6.

**Rejected: move the tree and rewrite paths, with no symlink.** The 174 frozen dylibs carry absolute `LC_RPATH`s. Editing them with `install_name_tool` changes the measured artifact, which conflicts with release rule 1. Leaving them unedited makes them unloadable. On top of that it needs:
- 14 code edits
- 16+ venvs re-created or sed-patched; the gemma venv carries an undocumented in-place kauldron patch (plan.md section 4), so a rebuild loses it
- `git worktree repair` in 3 repos

**Timing.** Move between releases, not during one: after 0.12.0 ships, or before the 0.12.0 candidate is frozen. Then every 0.12.0 gate number is measured on one disk configuration (rule 1). Do not move between the candidate freeze and the gate report.

## 1. What is pinned to absolute paths (measured)

### 1.1 uv venvs
- Each `pyvenv.cfg` has `home = ~/.local/share/uv/python/cpython-3.1x...` (internal, 168 MB).
  - `bin/python` is a symlink there: 27 symlinks across all venvs.
  - **This directory must stay internal and must never be uninstalled.** Every venv dies without it.
- Shebangs (counted per venv):
  - `.venv`: 26 × `/Users/oleg/metaljax/.venv/bin/python`
  - 11 bench venvs (bench, bench0110, bonsai, gemma, jax0112, jax0120, mflux, mlxsrc, texmo012, torch, maxtext/venv): `~/.cache/metaljax-bench/...` paths, which resolve through the `~/.cache` symlink
  - `venvs/mlxlm-main` and `maxtext/venv012`: `/Users/oleg/metaljax/cache/bench/...`
- Editable `.pth` files:
  - `/Users/oleg/metaljax/src`: .venv and 8 bench venvs
  - `mlx-src/python`: mlxsrc
  - the maxtext repo `src`: venv and venv012
- uv venvs are not relocatable. **Both symlink options keep every one of these paths valid, so no venv needs touching.**
- 11 more venvs sit inside logs: `logs/jax0120/benchprobe/venv-*` (14.4 GB), `logs/jax0120/venv-jax0120`, `logs/mlx-vendoring/venv-nomlx`, and `wheel-native/venv{,-p18}`.
- uv link mode is the macOS default, `clone`. No hardlinks were found in any venv, so venv files are APFS clones of `~/.cache/uv` entries.
  - `du` counts the shared blocks twice: the 24 GB uv cache plus the venvs is less physical space than the sum.
  - Copying the venvs to another volume un-clones them, so they take their full size there.
  - Deleting the internal originals frees only their unshared blocks until `uv cache prune` runs.
  - Building venvs on the drive while the cache is internal makes uv fall back to copying, with a warning. Set `UV_LINK_MODE=copy`, or put `UV_CACHE_DIR` on the drive.

### 1.2 bazel
- The output base is `md5(physical workspace path)`. Verified: `md5("/Users/oleg/metaljax/plugin-native")` = `184815d50a5cde2694b1d21cbebd62c4`, the main base.
  - The bazel client canonicalizes the cwd: macOS `getcwd()` is physical.
  - So a whole-tree move gives every workspace a NEW base, keyed by `/Volumes/mj/...`.
  - The first build after the move is cold for that base. Every old base (172 GB in `/private/var/tmp/_bazel_oleg`) is then orphaned.
- 11 bases belong to live workspaces (`bazel-out` symlinks found): main, dreamy-almeida, wizardly-blackwell, wf_c8200652-de6-1…6, j012-ingest and j012-cumnan. The other ~33 are already orphans (see scout.md).
- `--disk_cache=~/.cache/metaljax-bazel` (38 GB) is set in **`plugin-native/.bazelrc:61`**. There is no `~/.bazelrc`, so the scout's attribution is wrong.
  - The cache is content-addressed. Action keys use execroot-relative paths, and the Darwin wrapper substitutes `__BAZEL_EXECUTION_ROOT__`, so it should survive the move.
  - A post-move rebuild should therefore be mostly cache hits. This is expected, not verified; the worst case is the ~331 s cold build.
  - The repository cache (1.1 GB) lives under `output_user_root/cache` and is shared by all bases, so XLA's external repos are not re-downloaded.
- Absolute paths in build files (8 lines):
  - `plugin-native/WORKSPACE:25`: the xla local_repository
  - `.bazelrc:30` and `:40-44`: the tensorflow.bazelrc import and the downloader config (moving to xla-d8679698 in A1, same prefix)
  - `third_party/mlx/workspace.bzl:29`: `_DEFAULT_MLX_DIR`
- **Recommendation: leave `output_user_root` at its default `/private/var/tmp/_bazel_oleg`, on internal.**
  - A base is ~4-5 GB.
  - Builds are small-file-heavy and fastest on the internal SSD.
  - A `startup --output_user_root=/Volumes/...` would also move the install base and the repository cache. Every fetch then re-downloads, and bazel breaks whenever the drive is absent.
  - Instead, delete the bases of retired worktrees, and optionally cap the disk cache with `build --experimental_disk_cache_gc_max_size=40G` (Bazel ≥7.4; the workspace runs 8.7.0).

### 1.3 `~/.cache` symlinks into the tree
- `huggingface`, `kagglehub` and `metaljax-bench` point to `/Users/oleg/metaljax/cache/...`.
- **Leave them as they are.** Both options keep `/Users/oleg/metaljax/cache/...` resolvable, so the volume name lives in exactly one symlink.
- If the volume is ever renamed, re-pointing that one symlink fixes everything.

### 1.4 git worktrees
- 13 worktrees of the main repo: `.claude/worktrees/*`.
  - Their `.git` files hold `gitdir: /Users/oleg/metaljax/.git/worktrees/<n>`.
  - `.git/worktrees/<n>/gitdir` points back with an absolute path.
- xla has 2 worktrees: `xla-91888df6` and `xla-d8679698`, gitdir `/Users/oleg/metaljax/xla/.git/worktrees/...`.
- mlx-src has 1: `.claude/worktrees/mlx-cumnan`, which is live (fix round 3).
- **With either symlink option nothing breaks and no `git worktree repair` is needed.** Git's toplevel reports the physical path, but both paths resolve.
- Without a symlink, run `git worktree repair` from each main repo, passing every worktree path.
- **`.gitignore` gotcha (Option C):** line 27 is `/cache/`, with a trailing slash. That only matches a directory. Once `cache` is a symlink, `git status` shows `?? cache` until the line becomes `/cache`. This is a one-line tracked edit, made in the same step.
- An external volume with "Ignore ownership" on (the default for external drives) makes git's safe.directory check fail with "dubious ownership". No `safe.directory` is configured. Enable ownership on the volume (section 2).

### 1.5 Claude Code
- `~/.claude/projects/-Users-oleg-metaljax` (598 MB of transcripts plus `memory/`) and `~/.claude.json` `projects["/Users/oleg/metaljax"]` are keyed by the path string. Four worktree keys exist as well.
- **Option C:** unchanged.
- **Option A:** if Claude Code takes the physical cwd, which Node's `process.cwd()` returns on macOS, sessions get a new key, `-Volumes-mj-metaljax`, with no memory.
  - Verify after the move: start a session and run `ls ~/.claude/projects`.
  - If a new key appears, copy or symlink `memory/` into it, or always open the project through the `/Users/oleg/metaljax` path if the app keeps the logical path.

### 1.6 Absolute paths in code, notes and logs
**Live code paths: 14 lines.**
- The 8 build-file lines in section 1.2.
- 6 scripts:
  - `scripts/release/gatelib.sh:7` (`MJ_ROOT`)
  - `scripts/build_native_wheel.sh:35`
  - `scripts/vendor_mlx.sh:35`
  - `scripts/cpu_parity.py:14`
  - `scripts/model_bench/final_run.sh:12`
  - `scripts/model_bench/row15_ladder.sh:22`
- Docs: `scripts/model_bench/versions.lock.md:16,84`, `RELEASING.md` (1) and `CLAUDE.md` (1).

**Paths baked into binaries.** Every plugin dylib carries 4 `LC_RPATH`s; the 4th is absolute. Across the 174 frozen dylibs in `cache/bench`:

| frozen dylibs | absolute rpath (MLX location) |
|---:|---|
| 150 | `/Users/oleg/metaljax/src/metaljax/lib/mlx/lib` (the currently staged vendored MLX) |
| 14 | `/Users/oleg/metaljax/.venv/.../site-packages/mlx/lib` (pip mlx 0.32.0 is still installed in .venv for these, incl. frozen-0.11.5-*, frozen-release-208ca0d1, frozen-gov*) |
| 4 + 1 + 1 + 1 + 1 | `~/.cache/metaljax-bench/mlx-{b1-sdk,t3-sdk,skipempty,combined,cumnan-sdk}/lib` |
| 1 | `~/.cache/metaljax-bench/venvs/gemma/.../mlx/lib` |
| 1 | a deleted scratchpad, so **frozen-0117-donate-ddb6c76a.dylib already cannot load** |

These paths are why the symlink is mandatory. A side fact: a frozen dylib pins the plugin, not MLX. It loads whatever MLX is at that path today.

**Citations, which stay valid under both options:**
- `~/.cache/metaljax-bench/...`: 49 in scripts, 13 in plugin-native/metal and runtime code comments, 1 in tests, 337 in notes, 7 in RELEASING.md.
- `~/.cache/{huggingface,kagglehub}`: 8 in scripts. Live ones: `check_mxfp4_checkpoint.py:36`, `convert_checkpoints.sh:33`, `wedge_repro.py:75`. Also 26 in notes.
- `/Users/oleg/metaljax`: 11 in notes.
- Logs: 6,978 of 15,925 text files under `logs/` cite these absolute paths. All of it is history; 670 are battery `.sh` scripts.
- 9 symlinks in logs point at `/Users/oleg/texmo` (internal).

**Convention after the move:** cite `~/.cache/metaljax-bench/...` or `/Users/oleg/metaljax/...`, never `/Volumes/mj/...`. Then citations survive a volume rename.
- Scripts that call `Path(__file__).resolve()` keep their internal path under Option C. Under Option A they print `/Volumes/...` paths into reports; this is cosmetic.

### 1.7 Must stay internal (or is system-owned)
- `~/.local/share/uv/python` (venv homes)
- `~/.claude` (project state)
- `/private/var/tmp/_bazel_oleg` (output bases; recommended to stay)
- `~/.cache/metaljax-bazel` and `~/.cache/uv` (could move; see above)
- `~/Library/Caches/bazelisk` (182 MB)
- `/tmp/metaljax-bench.lock` and the Claude scratchpads
- swap (`/System/Volumes/VM`, now 1 GB) and `/private/var/vm/sleepimage` (2 GB, hibernatemode 3)
- the Metal shader cache (`$DARWIN_USER_CACHE_DIR/com.apple.metal`, 3.2 GB, system-managed)
- `~/texmo` (103 GB): Oleg's project and the read-only acceptance workload, not metaljax's

## 2. Filesystem

**APFS, GUID partition map, case-insensitive (plain "APFS"), the same as the internal volume.**
- **Case-sensitive APFS:** paths with the wrong case that work today, such as HF `models--Qwen--...` directories and Python packages, would fail only on the drive.
- **Encrypted APFS:** acceptable (hardware AES); FileVault is off internally, so plain APFS matches.
- **exFAT: no.**
  - It has no symlinks, which breaks:
    - HF `snapshots/ -> ../../blobs` (relative symlinks, verified)
    - venv `bin/python`
    - bazel convenience links
    - the `~/.cache` links
  - It also lacks:
    - POSIX permissions and exec bits (llama.cpp, frozen dylibs)
    - xattrs (it litters `._*` files)
    - APFS clones
    - journaling, so an unplug can corrupt the volume
- **HFS+:** works, but has no clones and is slower on SSD.

**Volume name:** short, no spaces (bazel and many scripts break on spaces), and unique, e.g. `mj`. A second volume with the same name mounts as `/Volumes/mj 1` and silently breaks the symlink.

**Settings (Oleg, system settings):**
- `sudo diskutil enableOwnership /Volumes/mj`, i.e. clear "Ignore ownership on this volume". Needed for git's ownership check and for sane modes.
- Add the volume to Spotlight's Search Privacy list before copying. Otherwise mds indexes ~1 TB of blobs during benchmarks. The internal Data volume is indexed today.
- Time Machine has no destination configured (`tmutil destinationinfo`), so nothing in metaljax is backed up now. External volumes are excluded by default anyway. The drive becomes the only copy of non-reproducible KEEP data: logs cited by notes and gate reports, frozen release binaries, converted checkpoints, and gated or removed HF repos. Consider a second copy of that subset.

**TCC:** a Thunderbolt NVMe volume is a "Removable Volume".
- Terminal (or iTerm), Claude.app, VS Code and Xcode each get a prompt on first access.
- A process with no UI to prompt, such as a background agent started headless or a launchd job, gets EPERM instead of a prompt.
- Grant "Removable Volumes" (Files & Folders), or Full Disk Access, to those apps once, interactively, before the first unattended battery.

## 3. Performance and release rule 1

**The drive.**
- Ports: Bus 0 and Bus 1 are Thunderbolt 5 ("Up to 120 Gb/s"). Bus 2 is a 40 Gb/s link to the Dell U4025QW.
- **Plug the drive straight into a free TB5 port**, not into the monitor's downstream port, which is 40 Gb/s and shares bandwidth with the display.
- Typical sequential reads, not measured here:
  - TB5 enclosure with a PCIe 4.0 x4 NVMe: ~6-6.9 GB/s
  - TB4/USB4: ~3-3.8 GB/s
- Sustained writes after the SLC cache depend on the SSD: QLC drops below 1 GB/s, so prefer TLC with DRAM.
- Small-file and random I/O carries extra latency per I/O over TB: git on llvm-project, bazel analysis, Python imports. Option C keeps all of that internal.
- The internal SSD's speed was not measured, because live work was running and a big read pollutes the page cache.
  - Measure both disks on an idle machine under the bench lock.
  - Read a cold checkpoint shard with F_NOCACHE, e.g. `python -c` with `fcntl(fd, 48, 1)` (48 = F_NOCACHE) and 64 MB reads.
  - Record both numbers in the move note.

**Which numbers depend on the disk:**
- **Headline cells: no.** Warm decode ms/tok, ms/step and forward ms (STATUS.md, models.md, gate C1) run on resident weights. Swap is still internal.
- **metaljax ingest: no**, at any TB4+ drive.
  - Measured fill rates were 0.30-1.2 GB/s (`notes/no-panic-governor.md` table, `notes/ingest-cadence-2026-08-12.md:129` 0.35/0.42 GB/s).
  - Under pressure the governor paces ingest to `METALJAX_MEM_THROTTLE_KBPS` (1 GB/s).
  - So `ingest_test.py --checkpoint` results (moved_gb, peaks) should not move. Its page-cache growth profile can still shift with read-ahead speed.
- **`release_page_cache` / `sweep_page_cache` (`runtime/memory.cc:216`, `:289`):** behaviour is unchanged.
  - The `msync(MS_INVALIDATE)` drop is volume-independent.
  - Dropped pages are re-read from the drive if touched again. This costs load time only on a reload (the "hot-cache rung 3" note).
- **YES, these depend on the disk:**
  - every `load_s` column: `scripts/model_bench/README_{keras_extra,maxtext,llamacpp,comparisons}.md`. llama.cpp's is "file warm in the page cache", so it does not depend on the disk only when warm.
  - STATUS.md row 20 "load 12 s". 102.9 GB in 12 s is 8.6 GB/s, faster than any TB5 enclosure. The row left the suite in 0.11.9.
  - the "load ~20-30×" sentence under the STATUS table
  - cold-run figures such as CLAUDE.md's 31B "502 s → 90.6 s" (history)
  - battery and suite wall times in gate reports: final_run.sh 22.2 min, pinned suite 24.0 min
  - checkpoint conversion times (`convert_checkpoints.sh`, read and write on the same drive)
  - HF and kaggle downloads
- **Rule 1 consequence:** the first release after the move re-measures every row anyway ("All 21 model rows on the release binary", plan.md). Additionally:
  - (a) re-measure, or label with the disk they came from, any `load_s` or load-ratio figure carried into a release table
  - (b) state the disk configuration in the gate report header
  - (c) do one same-binary A/B before deleting the internal copy: a load-heavy row such as row 1 or row 8, checkpoint on internal vs external, for load_s and decode. Then "the disk did not move warm cells" is a measured fact, not an assumption.

## 4. The no-panic contract and internal free space

- Swap and the sleepimage stay on the internal container. The governor (`memory.cc`) watches physical memory only: `host_statistics64`, pressure level, claimed and file pages. It reads no swap or disk-free figure, and neither does `mem_guard.sh` beyond logging `vm.swapusage`. Nothing in the tree checks free disk.
- Measured swap need, across 1,904 guard and flight logs under `logs/`:
  - peak **8.85 GB**: `logs/r1-distill-32b-0804-095500-flight.log`, the pre-governor keras R1 load the guard killed (2026-08-04)
  - every run since the 2026-08-12 batteries peaks at ≤ **1.01 GB**
  - swap grows in 1 GB swapfiles; `vm.compressor_pool_size` is 192 GB
- When the container runs low, macOS stops creating swapfiles. The compressor then saturates, which triggers the low-memory alert, jetsam kills, and in the worst case a watchdog wedge. Disk-full is a path to the failure the contract forbids, independent of the governor.
- **Floor:** never start a big-model row, battery or gate with less than **40 GB free internal**. That is 4× the worst swap ever measured, 1 GB swapfile granularity, the 2 GB sleepimage, and room for /tmp scratch and logs that remain internal.
- **Target:** ≥ **100 GB** (~5 %). macOS updates stage ~20-30 GB, and APFS slows near full.
- At the audit's start (22 GiB) the floor was already violated. Fix it now, before any 0.12.0 battery, independent of the drive: delete the ~33 orphan bazel output bases (~140 GB internal, outside the tree).
- Suggested follow-up (Oleg's call): a free-disk preflight in `scripts/release/gatelib.sh` and `mem_guard.sh` that refuses to start below the floor.
- **Drive-specific hazards:**
  - Unplugging during a run turns mmap'd checkpoint pages into SIGBUS, which is a process crash, not a panic. Never eject during a battery.
  - `disksleep` is 10 min (`pmset -g`). An enclosure that powers down adds wake latency to the first read. Optionally `sudo pmset -a disksleep 0` (Oleg).
  - Use a reputable TB5 enclosure. A flaky PCIe tunnel under sustained I/O is the one new panic vector.
  - Slower refaults can lengthen reclaim stalls. That is the panic #7/#9 class, which the page-cache discipline exists to prevent.
  - Under rule 1 the post-move gate runs rows 1/8/9/10/12, so the contract is re-verified on the external configuration as part of the gate.
- **Unmounted-drive behaviour (Option C):**
  - `~/.cache/{huggingface,kagglehub,metaljax-bench}` dangle, so HF and kagglehub calls fail. This affects any non-metaljax tool too, because the HF cache already lives in the tree.
  - `gatelib.sh:20-23` silently skips the frozen-binary default when `frozen-path.txt` is missing. Its `GATE_DIR` under `~/.cache/metaljax-bench` should then fail loudly. Check that the volume is mounted before any gate run.

## 5. Move order (Option C), with the release cycle kept working

1. **Now, no drive needed.** Bring internal free space to ≥ 64 GB.
   - Delete the orphan bazel bases and `~/Library/Caches/vscode-cpptools/ee51b8783a48e1a606562aa6721e9598`: 8.8 GB, the VS Code C/C++ index of `/Users/oleg/metaljax`, last written 2026-09-19.
   - Take the other areas' internal DELETE items.
   - Oleg runs all deletions.
2. **Finish 0.12.0 on the internal disk.** Candidate, A/B, pinned suite, gate, wheel. One disk configuration per release.
3. **Prune before copying.** There is no point carrying orphans.
   - Apply the other areas' DELETE list inside `cache/`, plus the REGENERABLE items Oleg chooses not to keep. Likely candidates: retired-row models such as row 20's 96 GB, GGUF/HF duplicates, stale logs, orphan frozen dylibs, mlx-* build dirs, the benchprobe venvs once 0.12.0 ships.
   - Keep each frozen dylib together with its MLX dir (section 1.6 table).
   - Retire merged worktrees and their bazel bases.
4. **Prepare the drive** (section 2): APFS case-insensitive, GUID, name `mj`, `enableOwnership`, Spotlight privacy, TCC grants, a TB5 port, optionally disksleep 0. Measure both disks (section 3).
5. **Quiesce.**
   - No workflows or agents, no python from bench venvs, no HF downloads.
   - `bazel shutdown` in any workspace under `cache/` (the xla-scout `pn-*` copies).
   - Close VS Code.
   - Check: `lsof 2>/dev/null | grep /Users/oleg/metaljax/cache` is empty.
6. **Copy.** `ditto /Users/oleg/metaljax/cache /Volumes/mj/metaljax/cache`. ditto keeps symlinks, xattrs, ACLs and modes. The system rsync is openrsync 2.6.9-compatible; avoid it for -X/-A.
   - Mirror the tree layout (`/Volumes/mj/metaljax/cache`), so a later whole-tree move is just moving the rest in.
   - Expect ~15-60 min for ~1 TB, depending on the drive's sustained write speed.
7. **Verify the copy.**
   - Same file count and bytes: `find . | wc -l` and `du -sk` on both sides, plus a sorted `find` diff.
   - HF LFS blob names ARE sha256 digests, so `shasum -a 256` a sample of blobs and compare each digest to its own filename.
8. **Swap atomically.** `mv /Users/oleg/metaljax/cache /Users/oleg/metaljax/cache.old && ln -s /Volumes/mj/metaljax/cache /Users/oleg/metaljax/cache`. Edit `.gitignore` `/cache/` → `/cache` and commit.
9. **Smoke, GPU-light first, then under the lock.**
   - Check that `~/.cache/{huggingface,kagglehub,metaljax-bench}` resolve.
   - For each bench venv plus `maxtext/venv012`, run `bin/python -c 'import jax, metaljax'`.
   - Load one frozen dylib through `METALJAX_PLUGIN_PATH` (smoke_test).
   - Run `ingest_test.py --checkpoint <HF snapshot>` under `mem_guard.sh` and the lock.
   - Run one load-heavy row as an A/B against its gate value (section 3 (c)).
   - Check `git status`: clean apart from the gitignore edit.
10. **Keep `cache.old`** for a few days of normal use. Then Oleg deletes it, which is where the ~1 TB internal is reclaimed.
    - Afterwards, optionally run `uv cache prune` and cap the bazel disk cache.
    - Keep ≥ 100 GB free.

**Option A deltas (whole tree):**
- In step 5, also `bazel shutdown` every workspace.
- Steps 6-8 apply to the whole tree: `mv metaljax metaljax.old; ln -s /Volumes/mj/metaljax metaljax`. No gitignore edit is needed.
- In step 9, also:
  - run the first `bazel build //metal:libmetal_pjrt_native.dylib`, a new output base with disk-cache hits; check `bazel info output_base`
  - check the Claude Code project key (section 1.5)
  - re-open VS Code, which re-indexes
- Finally, delete the old internal bazel bases. Their files are read-only, so `chmod -R u+w` first. Oleg runs it.
