# The metaljax native PJRT plugin: an xla::PjRtClient subclass wrapped into a
# full PJRT C API by XLA's pjrt_c_api_wrapper_impl.
#
# This package holds the plugin shell (client / device / memory space / buffer
# plumbing) and the StableHLO -> tape lowering that stands between it and the
# shared executor runtime (//runtime).  The bazel helpers
# live in //build_defs.

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//build_defs:xla.bzl", "metaljax_cc_binary")

package(default_visibility = ["//visibility:public"])

licenses(["notice"])

cc_library(
    name = "metal_names",
    hdrs = ["metal_names.h"],
    deps = ["@com_google_absl//absl/strings:string_view"],
)

# How a stablehlo.compare orders its operands (metal_compare.h): shared by
# every reader of a compare -- the lowering's and msl_scan's.
cc_library(
    name = "metal_compare",
    hdrs = ["metal_compare.h"],
    deps = [
        "@llvm-project//mlir:IR",
        "@stablehlo//:stablehlo_ops",
    ],
)

# Reading IR through the identity aliases the lowering binds to their
# operands' slots (metal_alias.h): jax 0.12 wraps values in
# sdy.sharding_constraint under an explicit mesh.
cc_library(
    name = "metal_alias",
    hdrs = ["metal_alias.h"],
    deps = [
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
    ],
)

cc_library(
    name = "metal_stream",
    srcs = ["metal_stream.cc"],
    hdrs = ["metal_stream.h"],
    deps = [
        ":metal_attempt",
        "//runtime",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@mlx",
    ],
)

cc_library(
    name = "metal_dtypes",
    srcs = ["metal_dtypes.cc"],
    hdrs = ["metal_dtypes.h"],
    deps = [
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings",
        "@llvm-project//mlir:IR",
        "//runtime",
        "@mlx",
        "@xla//xla:xla_data_proto_cc",
    ],
)

# The four plugin-shell / lowering sources below use absl's status macros
# UNQUALIFIED (ASSIGN_OR_RETURN / RETURN_IF_ERROR, ~316 uses).  Through XLA
# 131bf41 they arrived via xla/tsl/platform/status_macros.h, which defined
# ABSL_DEFINE_UNQUALIFIED_STATUS_MACROS and included
# absl/status/status_macros.h; XLA deleted that header (it spells them
# ABSL_ASSIGN_OR_RETURN now).  Same absl LTS (20260526.0) at both pins, so
# defining the macro per target and including absl's header directly is the
# identical expansion -- absl documents exactly this local_defines spelling.
_UNQUALIFIED_STATUS_MACROS = ["ABSL_DEFINE_UNQUALIFIED_STATUS_MACROS"]

# What MLX throws at a PJRT entry point, as a status (metal_attempt.h): the
# one mapping the buffer's byte exits and the client's host transfer share.
cc_library(
    name = "metal_attempt",
    srcs = ["metal_attempt.cc"],
    hdrs = ["metal_attempt.h"],
    deps = [
        "//runtime",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "metal_buffer",
    srcs = ["metal_buffer.cc"],
    hdrs = ["metal_buffer.h"],
    local_defines = _UNQUALIFIED_STATUS_MACROS,
    deps = [
        ":metal_attempt",
        ":metal_dtypes",
        ":metal_stream",
        "//runtime",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@mlx",
        "@xla//xla:literal",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/tsl/platform:statusor",
    ],
)

# The recognizers, as passes over the parsed module (P17).  The analysis is
# structural and the packing runs on concrete buffers at the first execute;
# `metal_lowering` consults the plan and supplies the prologue evaluator.
cc_library(
    name = "metal_recognize",
    srcs = [
        "metal_gdn.cc",
        "metal_mla.cc",
        "metal_moe.cc",
        "metal_norm.cc",
        "metal_proj.cc",
        "metal_qmm.cc",
        "metal_ragged.cc",
        "metal_rope.cc",
        "metal_sdpa.cc",
        "metal_stacked.cc",
    ],
    hdrs = ["metal_recognize.h"],
    deps = [
        ":metal_compare",
        ":metal_dtypes",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "//runtime",
        "@mlx",
        "@stablehlo//:stablehlo_ops",
    ],
)

# msl_scan's planning half (M5b): the loop-body analysis, the mode choice and
# the three MSL emitters.  The LAUNCH half is //runtime's `MslPlan`, which is
# shared with Stage 1 -- this library only produces the recipe it parses.
cc_library(
    name = "metal_msl",
    srcs = [
        "metal_msl.cc",
        "metal_msl_emit.cc",
    ],
    hdrs = ["metal_msl.h"],
    deps = [
        ":metal_alias",
        ":metal_compare",
        ":metal_dtypes",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "//runtime",
        "@stablehlo//:stablehlo_ops",
    ],
)

# StableHLO -> the executor's tape.  Depends on the runtime (for the opcode
# and dtype registries and the Program itself) and on the StableHLO dialect,
# and on no part of the plugin shell: a lowering is a pure function of the
# module.
cc_library(
    name = "metal_lowering",
    srcs = ["metal_lowering.cc"],
    hdrs = ["metal_lowering.h"],
    local_defines = _UNQUALIFIED_STATUS_MACROS,
    deps = [
        ":metal_alias",
        ":metal_attempt",
        ":metal_compare",
        ":metal_dtypes",
        ":metal_msl",
        ":metal_names",
        ":metal_recognize",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "//runtime",
        "@mlx",
        "@stablehlo//:stablehlo_ops",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        # `mhlo.layout_mode` is parsed with XLA's own LayoutMode::FromString,
        # the parser jaxlib's ifrt side reads the same attribute with
        # (already in the image through //xla/pjrt:utils).
        "@xla//xla/pjrt:layout_mode",
    ],
)

# The serialized-executable codec (metal_serialize.h): framing, CRC and the
# refusals, with no MLIR, MLX or device in it, so its test runs anywhere.
cc_library(
    name = "metal_serialize",
    srcs = ["metal_serialize.cc"],
    hdrs = ["metal_serialize.h"],
    deps = [
        "@com_google_absl//absl/crc:crc32c",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "metal_serialize_test",
    size = "small",
    srcs = ["metal_serialize_test.cc"],
    deps = [
        ":metal_serialize",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "metal_executable",
    srcs = ["metal_executable.cc"],
    hdrs = ["metal_executable.h"],
    local_defines = _UNQUALIFIED_STATUS_MACROS,
    deps = [
        ":metal_attempt",
        ":metal_buffer",
        ":metal_lowering",
        ":metal_names",
        ":metal_recognize",
        ":metal_serialize",
        ":metal_stream",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Transforms",
        "//runtime",
        "@mlx",
        "@stablehlo//:stablehlo_passes",
        "@stablehlo//:stablehlo_passes_optimization",
        "@stablehlo//:version",
        "@xla//xla/pjrt/c:pjrt_c_api_hdrs",
        "@xla//xla/tsl/lib/strings:proto_serialization",
        "@xla//xla:debug_options_flags",
        "@xla//xla:shape_util",
        "@xla//xla:util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla:shape_layout",
        "@xla//xla/hlo/ir:hlo",
        "@xla//xla/hlo/translate:stablehlo",
        "@xla//xla/hlo/translate/mhlo_to_hlo:module_attributes_exporter",
        "@xla//xla/mlir/utils:error_util",
        "@xla//xla/mlir_hlo:mhlo_passes",
        "@xla//xla/mlir_hlo:stablehlo_extension_passes",
        "@xla//xla/pjrt:mlir_to_hlo",
        "@xla//xla/service:hlo_module_config",
        "@xla//xla/service:hlo_proto_cc",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/pjrt:utils",
        "@xla//xla/service:call_inliner",
        "@xla//xla/service:computation_layout",
        "@xla//xla/service:device_assignment",
        "@xla//xla/tsl/platform:statusor",
    ],
)

cc_library(
    name = "metal_client",
    srcs = ["metal_client.cc"],
    hdrs = ["metal_client.h"],
    local_defines = _UNQUALIFIED_STATUS_MACROS,
    deps = [
        ":metal_attempt",
        ":metal_buffer",
        ":metal_dtypes",
        ":metal_executable",
        ":metal_lowering",
        ":metal_names",
        ":metal_serialize",
        ":metal_stream",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:BytecodeWriter",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@mlx",
        "@tsl//tsl/platform:fingerprint",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:mlir_to_hlo",
        "@xla//xla/pjrt:pjrt_compiler",
        "@xla//xla/pjrt:pjrt_device_description",
        "@xla//xla/pjrt:pjrt_executable",
        "@xla//xla/tsl/platform:statusor",
    ],
)

cc_library(
    name = "metal_c_pjrt",
    srcs = ["metal_c_pjrt.cc"],
    hdrs = ["metal_c_pjrt.h"],
    deps = [
        ":metal_client",
        "//runtime",
        "@com_google_absl//absl/status",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt/c:pjrt_c_api_hdrs",
        "@xla//xla/pjrt/c:pjrt_c_api_layouts_extension_hdrs",
        "@xla//xla/pjrt/c:pjrt_c_api_shardings_extension_hdrs",
        "@xla//xla/pjrt/c:pjrt_c_api_status_utils",
        "@xla//xla/pjrt/c:pjrt_c_api_wrapper_impl",
    ],
    alwayslink = 1,
)

# The loadable plugin.  METALJAX_PLUGIN_PATH should point at this file.
#
# The executor runtime rides along before anything calls it: it is alwayslink,
# so every one of its objects is really in this dylib, and that is what proves
# the tape, libmlx and XLA's statically-linked LLVM/MLIR/absl can share one
# image.  Discovering otherwise while wiring up CompileAndLoad would be a much
# worse place to find out.
#
# `exported_symbols.exp` is what makes the dylib loadable into a process that
# already holds another statically-linked protobuf or LLVM (TensorFlow,
# array_record): see the file for the failure it prevents.  It also lets ld64
# dead-strip everything unreachable from those few symbols, which is most of
# the image.
metaljax_cc_binary(
    name = "libmetal_pjrt_native.dylib",
    additional_linker_inputs = ["exported_symbols.exp"],
    linkopts = ["-Wl,-exported_symbols_list,$(location exported_symbols.exp)"],
    linkshared = True,
    deps = [
        ":metal_c_pjrt",
        "//runtime",
    ],
)

# Phase 2 P1: the executor runtime driven from a process with no interpreter
# in it.  Depends on //runtime and @mlx and on nothing else -- no XLA,
# no plugin -- because the claim being tested is exactly that the tape stands
# on its own.
#
# `local`: the test talks to the Metal device and MLX writes its compiled
# kernels to the user's cache directory, neither of which survives bazel's
# darwin sandbox.
cc_test(
    name = "runtime_gil_free_test",
    size = "small",
    srcs = ["runtime_gil_free_test.cc"],
    tags = ["local"],
    deps = [
        ":metal_stream",
        "//runtime",
        "@mlx",
    ],
)

# A thread's first `BindThread` (one insert into MLX's process-wide
# command-encoder map) against a thread evaluating under the submission lock
# (lookups in that map): waves of fresh threads through many rehashes, every
# lookup found and every value right.  Fails on a plugin that creates the
# stream outside the lock (notes/bindthread-race-2026-11.md).  `local` as
# above.
cc_test(
    name = "bindthread_race_test",
    size = "small",
    srcs = ["bindthread_race_test.cc"],
    tags = ["local"],
    deps = [
        ":metal_stream",
        "//runtime",
        "@com_google_absl//absl/status",
        "@mlx",
    ],
)

# A thread's FIRST entry when Metal refuses it a command queue (the
# interposer below, `metaljax_test_refuse_queue`): every class of entry point
# -- a transfer in, an execute, the host reads, a device copy, a compile --
# returns RESOURCE_EXHAUSTED with nothing escaping and one queue asked of
# Metal, a bound thread keeps working, and
# the same thread's next entry binds once queues are allowed again.  It also
# counts what 200 refused binds leave in MLX's stream list.  Re-executes
# itself under the interposer, as buffer_layout_test does (whose comment says
# why a cc_test `env` cannot load it).  `local` as above.
cc_test(
    name = "bind_refused_test",
    size = "small",
    srcs = ["bind_refused_test.cc"],
    data = [":rsrc_limit_interpose.dylib"],
    env = {"METALJAX_TEST_INTERPOSER": "$(rootpath :rsrc_limit_interpose.dylib)"},
    tags = ["local"],
    deps = [
        ":metal_client",
        ":metal_stream",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@llvm-project//mlir:IR",
        "@mlx",
        "@xla//xla:literal",
        "@xla//xla:shape_util",
        "@xla//xla/pjrt:maybe_owning_mlir_module",
        "@xla//xla/pjrt:mlir_to_hlo",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_executable",
    ],
)

# `retire_failed_eval` under METALJAX_CONCURRENT_EXECUTE=1: the retire
# commits there too, on a real leftover of an eval that threw, and the stream
# is whole after it.  This pins the function every retiring rung calls; which
# rungs call it is pinned end to end only where a test can steer a failure
# into them (tests/test_failed_eval.py's pack wave, in both modes) -- the
# submit-ahead failure (runtime/control.cc) is not one: the cap cannot be
# steered into a speculative step.  Its own binary, because the mode is read
# once per process.  `local` as above.
cc_test(
    name = "retire_concurrent_test",
    size = "small",
    srcs = ["retire_concurrent_test.cc"],
    tags = ["local"],
    deps = [
        "//runtime",
        "@mlx",
    ],
)

# The collector pool's lifecycle (runtime/host.cc THE ROUNDS), with a C hook
# standing in for the loader's: a burst of concurrent rounds gets a thread
# each, the threads beyond the kept two exit once idle and their slots are
# reused, no slot keeps a stale "busy" that would turn collection off past
# the bound, and each way a round ends (collected, declined, timed out, past
# the bound, a collector's own thread) is told apart.  `local` as above.
cc_test(
    name = "gc_collector_test",
    size = "small",
    srcs = ["gc_collector_test.cc"],
    tags = ["local"],
    deps = [
        "//runtime",
        "@mlx",
    ],
)

# The host-transfer staging pool (runtime/stage_pool.h) on its own: the
# sizes it serves, which kept block a request reuses, both bounds and the
# eviction order, the trim the governor's reclaim calls (the footprint back
# at base after it), and eight threads taking and giving back blocks while a
# ninth trims.  No device and no client.  `local` as above: the runtime it
# links brings MLX, whose dylib the sandbox would load from its runfiles.
cc_test(
    name = "stage_pool_test",
    size = "small",
    srcs = ["stage_pool_test.cc"],
    tags = ["local"],
    deps = [
        "//runtime",
    ],
)

# Test-only: answers MLX's iogpu.rsrc_limit lookup, so a test meets Metal's
# live-buffer cap at a tenth of it (the file's header says why: a process
# past 65,536 live Metal resources leaves kernel memory behind until a
# reboot), and can refuse Metal's no-copy buffer wraps on request, so a host
# transfer takes MLX's allocating fallback (`metaljax_test_refuse_nocopy`),
# and new command queues, so a thread's first bind is refused
# (`metaljax_test_refuse_queue`).  buffer_layout_test and bind_refused_test
# re-execute themselves under it.
cc_binary(
    name = "rsrc_limit_interpose.dylib",
    testonly = True,
    srcs = ["rsrc_limit_interpose.c"],
    linkshared = True,
)

# Non-default buffer layouts at the PJRT C++ boundary jax never reaches:
# BufferFromHostBuffer's device_layout, ToLiteral into a layout that is not
# the buffer's, CopyRawToHost, the external reference, a device copy -- plus
# what they keep resident (MLX active memory), the governor's refusal of a
# relayout, an eval MLX cannot allocate for (RESOURCE_EXHAUSTED, not an
# abort), a host transfer MLX cannot allocate for (the same, its staging
# block freed and its callback run once), and strided host views.  Its fill
# to Metal's live-buffer cap runs at a lowered cap: the test re-executes
# itself under the interposer above (METALJAX_TEST_INTERPOSER names it in the
# runfiles), and fails rather than skip if the cap did not come down
# (METALJAX_TEST_BUFFER_CAP=real fills the real one instead, still under the
# interposer with the cap left alone: the host transfers at the cap need its
# no-copy switch; `real-dry` checks that setup without filling the cap).
# `local` for the same reasons as above (Metal device, MLX kernel cache).
cc_test(
    name = "buffer_layout_test",
    size = "small",
    srcs = ["buffer_layout_test.cc"],
    data = [":rsrc_limit_interpose.dylib"],
    env = {"METALJAX_TEST_INTERPOSER": "$(rootpath :rsrc_limit_interpose.dylib)"},
    tags = ["local"],
    deps = [
        ":metal_attempt",
        ":metal_buffer",
        ":metal_client",
        ":metal_stream",
        "//runtime",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@llvm-project//mlir:IR",
        "@mlx",
        "@xla//xla:literal",
        "@xla//xla:shape_util",
        "@xla//xla/pjrt:maybe_owning_mlir_module",
        "@xla//xla/pjrt:mlir_to_hlo",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_executable",
    ],
)
