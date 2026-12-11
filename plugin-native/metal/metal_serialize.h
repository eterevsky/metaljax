/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

The bytes of a serialized executable (PJRT `SerializeExecutable` /
`LoadSerializedExecutable`), as a codec with nothing else in it: no MLIR, no
MLX, no device -- so the refusals can be tested on their own
(metal_serialize_test.cc).

What a blob IS: the program the executable was compiled from (the StableHLO
module the executable keeps as MLIR bytecode, `LoweredProgram::stablehlo`),
the compile options, and a text of the executable's boundary.  Nothing
derived from a compile -- no tape, no kernel, no constant the fold settled --
so loading one is an ordinary compile of the stored module in the loading
process (MetalClient::LoadSerializedExecutable).  It caches nothing and saves
no compile time; it exists so that the PJRT surface jax uses
(`jax.experimental.serialize_executable`) works.

THREAT MODEL.  The CRC detects damage (truncation, bit rot, a torn write); it
does not authenticate.  Whoever can write a blob can recompute the CRC, and
the expected identity is printed in the refusal, so loading a blob is
compiling a program supplied by whoever stored it -- jax's own route to these
bytes is a pickle, which runs arbitrary code anyway.  What the load
guarantees is that it does no worse than an ordinary compile of the same
module would, plus these cheap defences against crafted bytes: every length
is checked before it is used; the identity (4 KiB), options (1 MiB) and
signature (4 MiB) are capped; the module must be MLIR bytecode (the text
parser recurses without bound); the stored compile options are bounded by
the program (StoredOptionsBudget) before protobuf parses them, may ask for
exactly 1 x 1 devices (XLA's DeviceAssignment::Deserialize allocates
replica_count x computation_count before validating them), and their layouts
are checked structurally against @main before XLA builds a Shape from any of
them; a module calling a host callback is refused at load as at save; an
exception from the parse, FromProto or the compile becomes a status; and
every piece of blob-derived text in a refusal is escaped and bounded.
Measured after these (tests/test_serialize.py test_crafted_options_bounded,
peak RSS of a child): a full 1 MiB crafted options region grows the process
by 2.1 MB (the bytes themselves; refused unparsed), and the worst, a region
just under a small program's budget that protobuf does parse (~33,000 empty
layouts), by 3.9 MB.  (Before: 1 MiB of empty result-layout tuple elements
loaded and pinned ~400 MB.)

The default fuzz (tests/test_serialize.py test_mutation_fuzz_parsed_regions)
mutates the regions this code parses -- header, identity, options,
signature -- with the CRC recomputed: zero signal deaths required.  What
these defences do NOT cover is MLIR's bytecode reader itself, which is not
robust against crafted bytes: the opt-in module-region fuzz
(METALJAX_TEST_FUZZ_MODULE=1) met three segfaults and one endless loop in
it in 1,000 mutations of a 2 KB module on one build, and jaxlib's own MLIR
fails the same way on the same bytes -- so an ordinary `compile_and_load`
of them dies before this plugin is reached, and the load is no worse.  Not
tested either: deeply nested regions inside bytecode (the reader's
recursion).

Layout, format 1 (all integers little-endian):

  offset size  field
  0      8     magic "MJXEXEC\0"
  8      4     format version (u32) = 1; a reader accepts exactly its own
  12     4     flags (u32), 0; a reader refuses any other value
  16     4     CRC-32C of bytes [24, end)
  20     4     identity length (u32), at most kMaxIdentity
  24     8     options length (u64), at most kMaxOptions
  32     8     module length (u64)
  40     8     signature length (u64), at most kMaxSignature
  48     ...   identity | options | module | signature

Plain framing rather than a protobuf: no 2 GiB cap on the module, and nothing
is allocated from a declared length before that length has been checked
against the bytes actually given (the parts come back as views into the
blob).  DecodeExecutable's checks, in the code's order; no part is looked at
before all of them have passed (metal_serialize_test.cc pins the order):

  check                                  status
  size >= 8 and the magic                INVALID_ARGUMENT    not a metaljax executable
  size >= 12                             DATA_LOSS           truncated inside its header
  format version == 1                    FAILED_PRECONDITION another format
  size >= 48                             DATA_LOSS           truncated inside its header
  flags == 0                             FAILED_PRECONDITION unknown flags
  lengths sum to the size                DATA_LOSS           truncated / trailing bytes
  identity <= 4 KiB                      DATA_LOSS
  options <= 1 MiB                       DATA_LOSS
  signature <= 4 MiB                     DATA_LOSS
  CRC-32C                                DATA_LOSS           corrupt
  module starts with "ML\xefR"           DATA_LOSS           not MLIR bytecode
  signature printable ASCII              DATA_LOSS
  identity == this build's               FAILED_PRECONDITION another build

The identity is compared last so that a damaged identity reads as damage,
not as a foreign build.  Then MetalClient::LoadSerializedExecutable, in
order:

  the module parses (a throw included)   DATA_LOSS
  no host-callback custom call           FAILED_PRECONDITION
  -- only when the caller passes no options of its own (IFRT's load):
  the module has @main                   DATA_LOSS           (MainRanks)
  options <= StoredOptionsBudget         DATA_LOSS           (before the parse)
  the options parse                      DATA_LOSS
  1 replica x 1 partition, no larger
    device assignment                    DATA_LOSS
  layouts vs @main: none or one per
    argument; a result layout one shape
    or one per result; each an array of
    AT MOST its value's rank (the compile
    then requires exactly the value's
    shape), untiled                      DATA_LOSS           (before FromProto)
  XLA's FromProto                        its own code (a throw: DATA_LOSS)
  -- always:
  the compile                            its own code (a throw: INTERNAL)
  the boundary equals the saved one      FAILED_PRECONDITION

With the caller's options, a module without @main is the compile's refusal
(UNIMPLEMENTED), as for any compile.  The rows from "the module has @main" to
the layouts are MainRanks + HonouredOptions (metal_executable.h), and a
serialize runs the same two functions, then DecodeExecutable, on what it is
about to write and refuses to write anything they refuse
(FAILED_PRECONDITION, "this executable cannot be serialized: " and the load's
reason): a save never writes what these checks refuse at a load.  The last
two rows are not run again at a save: they passed when the executable was
compiled, and a load in a process whose settings change the lowering can
still meet them.

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#ifndef METALJAX_PLUGIN_NATIVE_METAL_METAL_SERIALIZE_H_
#define METALJAX_PLUGIN_NATIVE_METAL_METAL_SERIALIZE_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"

namespace metaljax {

inline constexpr absl::string_view kSerializedMagic{"MJXEXEC\0", 8};
inline constexpr uint32_t kSerializedFormat = 1;
inline constexpr size_t kSerializedHeader = 48;
inline constexpr uint64_t kMaxIdentity = 4096;
// How every refusal of a blob starts, the codec's and the load's.
inline constexpr absl::string_view kLoadRefused =
    "metaljax: serialized executable refused: ";
// A codec-level cap, checked before anything (the codec knows no program):
// 16 MiB of empty repeated ShapeProtos once grew a process by 1 GiB in
// protobuf's parse alone.  The real bound is the program's
// StoredOptionsBudget, checked at load before the parse; a serialize writes
// only the honoured fields: the compile option overrides (the caller's
// `compiler_options`, as much as the program's budget leaves), tens of
// bytes of counts, and ~30 bytes per layout.
inline constexpr uint64_t kMaxOptions = uint64_t{1} << 20;
inline constexpr uint64_t kMaxSignature = uint64_t{4} << 20;
// MLIR bytecode's magic ("ML\xefR", mlir/Bytecode/BytecodeImplementation.h).
inline constexpr absl::string_view kMlirBytecodeMagic{"ML\xefR", 4};

// The parts of a blob, as views into the bytes `DecodeExecutable` was given.
struct SerializedParts {
  absl::string_view identity;
  absl::string_view options;    // CompileOptionsProto, serialized
  absl::string_view module;     // MLIR bytecode
  absl::string_view signature;  // printable text, see BoundarySignature
};

std::string EncodeExecutable(absl::string_view identity,
                             absl::string_view options,
                             absl::string_view module,
                             absl::string_view signature);

// Every check above; `identity` is this build's.
absl::StatusOr<SerializedParts> DecodeExecutable(absl::string_view blob,
                                                 absl::string_view identity);

// The ranks of a program's arguments and results (@main's), what the stored
// compile options are bounded by.
struct ProgramRanks {
  std::vector<int64_t> arguments;
  std::vector<int64_t> results;
};

// The most bytes of compile options a serialize of a program with `ranks`
// writes, with margin: 64 KiB (the fixed fields and the option overrides)
// plus 256 + 32 per dim for every argument and result (one layout each).
// A load refuses more before protobuf parses them (protobuf's parse makes a
// message per repeated element: a 1 MiB region of 2-byte empty layouts is
// half a million of them); a serialize refuses to write more.
uint64_t StoredOptionsBudget(const ProgramRanks& ranks);

// Text that came out of a blob, fit for a status message: bytes outside
// printable ASCII (newline kept) as \xNN, cut at `max` input bytes.  jaxlib
// decodes a status message as UTF-8; raw blob bytes made it raise
// UnicodeDecodeError instead of the refusal.
std::string EscapeForStatus(absl::string_view text, size_t max = 2048);

// `status` with its message passed through EscapeForStatus (same code).
absl::Status EscapedStatus(const absl::Status& status);

}  // namespace metaljax

#endif  // METALJAX_PLUGIN_NATIVE_METAL_METAL_SERIALIZE_H_
