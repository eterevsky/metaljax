/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

One element-type table, read three ways: by the transfer path (PJRT wire type
-> device storage), by the lowering (MLIR element type -> the tape's dtype
code) and by the executable's result metadata (MLIR element type -> PJRT wire
type).  There is deliberately no second table: the tape's codes come from
`metaljax::dtype_codes()` at run time, keyed by the same names Stage 1's
src/metaljax/tape.py gated on, so a type the runtime cannot hold declines the
program instead of being guessed at here.

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#ifndef METALJAX_PLUGIN_NATIVE_METAL_METAL_DTYPES_H_
#define METALJAX_PLUGIN_NATIVE_METAL_METAL_DTYPES_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "llvm/ADT/APFloat.h"
#include "mlir/IR/Types.h"
#include "mlx/dtype.h"
#include "xla/xla_data.pb.h"

namespace metaljax {

// How a PJRT element type crosses the wire and what holds it on the device.
// Ported from native/metaljax_native.cc's `type_info`, rule for rule: bf16 is
// its own bits in both places (never staged through f32 -- that doubled the
// transfer and canonicalized NaN payloads), and f64/c128 pass through STORED
// as f32/c64, which is what makes an f64 buffer legal while an f64 COMPUTE
// declines.
struct WireType {
  mlx::core::Dtype device;  // dtype stored on the device
  size_t host_item;         // bytes per element on the PJRT wire
  bool widen;               // wire is f64/c128, device is f32/c64
  int lanes;                // f32 scalars per element when widening (1 or 2)
  // An EMULATED element type (s1/u1, i2/ui2, i4/ui4 and the f8/f6/f4
  // grids), whose device storage holds the VALUE in a wider dtype: the wire
  // byte is the type's own encoding, so the transfer is a per-element
  // CONVERSION rather than a copy.
  // `EmulatedKind` names which grid; -1 for every real type.
  int emulated = -1;
};

std::optional<WireType> WireTypeOf(xla::PrimitiveType type);

// The emulated grids, keyed by the same MLIR element names src/metaljax/
// dtypes.py's `EMULATED` used.  A "kind" is an index into that table; the
// encode/decode pair is llvm::APFloat's, which is the same specification
// ml_dtypes implements and is what the host transfer needs to agree with.
int EmulatedKindOfName(const std::string& name);
int EmulatedKindOfPrimitive(xla::PrimitiveType type);
// LOGICAL bits of one value (1 for the wire-only int1/uint1, 2 for i2/ui2,
// 4 for i4/ui4/f4, 6 for the f6 pair, 8 for f8) -- what XLA's memory layout
// counts and what a bitcast_convert reads, which is NOT the width of the
// storage the device holds it in.
int EmulatedBits(int kind);
// Wire byte -> value, and value -> wire byte (round to nearest, ties to even;
// overflow by the format's own rule -- an infinity, a NaN, or saturation).
// The byte is canonical: the bits above the format's width are ignored on
// decode and zero on encode.  f8E8M0FNU's encode is `E8m0Code` on the
// value's bits.
float EmulatedDecode(int kind, uint8_t code);
uint8_t EmulatedEncode(int kind, float value);

// float32 BITS -> f8E8M0FNU code: XLA:CPU's convert at the jax 0.12.1 pin.
// A power of two rounds up from 1.5 * 2^k (mantissa field >= 0x400000, ties
// up); a SUBNORMAL is 2^-127 (code 0) below 1.5 * 2^-127 and 2^-126 from it
// up -- the same rounding point as every other binade (mantissa field >=
// 0x600000; measured, the CPU of jax 0.12.1 against 0.12.0.1 differs on
// exactly the 2,097,152 positive subnormals 0x400001..0x5FFFFF plus their
// random-spread twins, 2,097,677 of the test's 18,880,512 patterns, first-
// contact e8m0-*.npy; XLA:CPU and ml_dtypes agreed on all 2^32 patterns at
// 0.12.0.1, when a subnormal above 2^-127 went to 2^-126:
// ~/.cache/metaljax-bench/logs/jax0120/narrowfloat-fix/
// e8m0_exhaustive_cpu.log); zero, a sign bit (-0 too), an infinity, a NaN
// and anything from 1.5 * 2^127 up are the NaN code 0xFF.  As integer
// arithmetic: 0xFF if u == 0 or u >= 0x7F400000 (unsigned, so every negative
// is caught too), else (u + (u < 0x800000 ? 0x200000 : 0x400000)) >> 23.  The device's copy of this rule is runtime/dtypes.cc `e8m0_code`
// (kNarrowCodec mode 1 and the convert's `quantize_emulated`);
// tests/test_narrow_bitcast.py holds both to XLA:CPU.
uint8_t E8m0Code(uint32_t f32_bits);

// The narrow FLOAT grids (f8*, f6*, f4E2M1FN) -- every emulated kind but the
// integer ones.  Their storage holds the VALUE (float16, and float32 for
// f8E8M0FNU), so wherever the type's own BITS are needed -- a host transfer,
// a constant, a bitcast_convert -- they are re-encoded.  For every grid in
// float16 storage, and for every decode, that is the two tables below, read
// by the transfers, the constant decoder and the bitcast's device-side codec
// alike, so those cannot disagree.  f8E8M0FNU's ENCODE is the one exception
// (its storage is float32, too wide for a table): the bit rule `E8m0Code`,
// implemented once on the host and once on the device, with the tests as the
// guard.
bool EmulatedIsFloat(int kind);
// Code -> storage BITS, 256 entries (a code's bits above the format's width
// are ignored, as on the wire): float16 bits, or float32 bits for
// f8E8M0FNU.  Values are exact.  A NaN code keeps its sign and its mantissa
// field, moved into the TOP mantissa bits of a float16 NaN -- f8E5M2 is
// literally float16's high byte, and this is that rule generalized -- so a
// decode followed by `EmulatedEncodeHalfTable` is the identity on EVERY
// code, NaN payloads included, which is what XLA's bitcast round trip is.
// The FNUZ formats' single NaN (0x80) is ml_dtypes' -NaN, and E8M0's (0xFF)
// a quiet +NaN.  nullptr for a kind that is not a float grid.
//
// What that buys is bit-exactness for codes that are MOVED -- a bitcast, a
// transfer, a gather, a select or a slice of non-constant data -- not for
// values that are COMPUTED.  The known differences from XLA:CPU, all of
// them older than these tables; the test in tests/test_narrow_bitcast.py
// that pins each is named (a strict xfail turns into an XPASS when the
// difference goes away):
//   * arithmetic NaNs: Metal's f32 ops return the canonical +NaN, XLA:CPU
//     quiets the operand's NaN and keeps its sign and payload (e5m2
//     add/sqrt 0x7E where CPU has 0x7F, e4m3 add 0x7C for 0xFC, e3m4 add
//     likewise) -- test_f8_computed_nan_codes_match_cpu, strict xfail;
//   * convert onto an f8 grid: the NaN's sign and payload are lost
//     (negative overflow to f8E4M3FN 0x7F where CPU has 0xFF; a -NaN to
//     E4M3/E3M4/E5M2 0x7C for 0xFC; E8M0's NaN 0xFF to f8E5M2 0x7E for
//     CPU's 0x7F) -- Metal's float32 -> float16 conversion canonicalizes
//     it, and keeping it is a per-element fix awaiting a decision --
//     test_f8_convert_keeps_a_nans_sign and
//     test_f8_convert_keeps_a_nans_payload, strict xfail;
//   * the FP4/FP6 grids hold a converted NaN as a NaN on the device: the
//     host transfer and the encode table map it to a zero, a device-side
//     read of the value sees the NaN (XLA:CPU's convert makes every NaN
//     f4E2M1FN -0, value and code -- test_f4_nan_read_on_device_is_cpus_zero,
//     strict xfail; its f6 converts do not compile, so the f6 behaviour is
//     held by the Metal-only guard test_f6_nan_convert_guard);
//   * E8M0's code 0 (2^-127, stored as the f32 subnormal 0x00400000) is
//     exact in storage, in a transfer and through a bitcast, but every
//     device-side READ of it as a number flushes it: a convert to bf16 is
//     0x0000 where CPU has 0x0040, `x.astype(f32) > 0` is False where CPU
//     has True, sin(code 0) encodes 0x00 for CPU's 0xFF and 1/code 0 0xFF
//     for CPU's 0xFE.  Metal's flush-to-zero, per element; MX scales of 0
//     (zero blocks) reach it, and a bf16 / f16 scaled_matmul output reads
//     those scales as 0 where CPU reads 2^-127 (equal products only where
//     CPU's own flush zeroes the multiply after) (~/.cache/metaljax-bench/
//     logs/jax0120/narrowfloat-review2-sem/probe_sem-5c348093.log, C1 and
//     C6; f8pairs-bitcast-5c348093.log there) --
//     test_e8m0_code0_reads_on_device, strict xfail;
//   * the float8 family is not re-gridded between ops (deliberate,
//     notes/cpp-p11-dtypes.md): every encode -- transfer, bitcast -- rounds
//     a computed value onto the grid once, which is why single ops match
//     XLA:CPU byte for byte, but a computed f8 READ at a wider precision
//     (`.astype(f32)`) shows the unrounded value (e4m3fn sqrt 110/256 and
//     x*y 162/256 values differ, e5m2 107 and 116), and a chain of ops
//     rounds once where CPU rounds after each (E8M0 `sqrt(x) + y`: 8 of
//     1024 codes, by one) (~/.cache/metaljax-bench/logs/jax0120/
//     narrowfloat-review2-sem/probe_unrounded-5c348093.log) -- the comment
//     in test_e8m0_values_computed_on_device_match_cpu;
//   * a CPU-side rounding: inside a loop body XLA:CPU converts f32 to
//     f4E2M1FN through float16, rounding twice (-2.50016 is float16's
//     -2.5, a tie, and goes to -2 where the f32 value rounds once to -3, as
//     on Metal, in ml_dtypes and in XLA:CPU outside a loop), which an mxfp4
//     quantize in a scan meets as 1-code differences
//     (~/.cache/metaljax-bench/logs/jax0120/narrowfloat/round4/
//     cpu_f4_rounding-cpu.log) -- test_f32_to_f4_rounds_once (Metal) and
//     test_f32_to_f4_in_a_scan_matches_cpu, strict xfail;
//   * and three CPU-side artifacts, where Metal keeps the exact byte and
//     XLA:CPU passes the f8 through a wider float and quiets or drops the
//     sign of its NaN: a dynamic_slice of part of an array (e5m2 0x7D ->
//     0x7F), a scan body over sliced xs (0x7D -> 0x7E, 0xFD -> 0xFE, 0xFF
//     -> 0xFE), and a select of a rank-0 NaN constant (0x7D, 0xFD -> 0x7F;
//     e4m3 0x7D -> 0x7C) (~/.cache/metaljax-bench/logs/jax0120/narrowfloat/
//     round3/cpu_artifacts2-cpu.log, cpu_artifacts-cpu.log) --
//     test_moved_f8_nans_keep_their_byte (Metal exact) and
//     test_cpu_changes_moved_f8_nans, strict xfail.
const std::vector<uint32_t>* EmulatedDecodeTable(int kind);
// float16 storage bits -> code, all 65536 of them, for every float grid but
// f8E8M0FNU (nullptr for that one -- its storage is float32 -- and for a
// kind that is not a float grid).  A non-NaN entry IS `EmulatedEncode` of
// that float16's value (RNE, overflow by the format's rule), so a value off
// the grid -- the float8 family is left unrounded between ops -- encodes the
// way the host transfer always has.  A NaN keeps its sign and as much
// payload as the format holds: the top mantissa bits for the IEEE-style
// grids (the quiet bit when none survive), S.1111.111 for f8E4M3FN, 0x80 for
// the FNUZ formats, and the FP4/FP6 rule of `EmulatedEncode` (a zero of the
// opposite sign) for the formats with no NaN.
const std::vector<uint8_t>* EmulatedEncodeHalfTable(int kind);

// The element-type name src/metaljax/tape.py keyed the dtype table by -- the
// MLIR type as printed ("i1", "ui8", "bf16", "complex<f32>").  Spelled out
// rather than printed so that a type nobody thought about (a quantized or
// sub-byte element) falls out as nullopt instead of matching by accident.
std::optional<std::string> TapeElementName(mlir::Type type);

// The tape's dtype code for an MLIR element type, or nullopt when the runtime
// has no entry for it (f64, the emulated sub-byte grids, anything exotic).
std::optional<int> TapeDtypeCode(mlir::Type type);

// The device dtype for an MLIR element type; nullopt for the same set.
std::optional<mlx::core::Dtype> MxDtypeOf(mlir::Type type);

// The PJRT wire type for an MLIR element type, for result metadata.
std::optional<xla::PrimitiveType> PrimitiveTypeOf(mlir::Type type);

}  // namespace metaljax

#endif  // METALJAX_PLUGIN_NATIVE_METAL_METAL_DTYPES_H_
