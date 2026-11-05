/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#include "metal/metal_dtypes.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/strings/str_cat.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlx/mlx.h"
#include "program.h"
#include "xla/xla_data.pb.h"

namespace metaljax {

namespace mx = mlx::core;

namespace {

// The emulated element types, in the `EMULATED` order of Stage 1's
// src/metaljax/dtypes.py (deleted 0.11.6, ef5774d) --
// which is also the order of the runtime's own grid table, though nothing
// depends on that: both sides key by NAME.  `sem` is nullptr for the
// integer grids (i4/ui4, and i2/ui2 since jax 0.11.2 exposes jnp.int2), whose
// encoding is the low `bits` of the byte, two's complement for the signed
// pair, and needs no float machinery.
//
// `wire_only` marks a type that crosses the PJRT wire but has no element type
// of its own in a program, so the lowering must never find it by name:
// jnp.int1 / jnp.uint1 (ml_dtypes >= 0.6, which a fresh jax 0.12 install
// pulls in).  jax lowers int1 to `i1`, which IS the predicate -- StableHLO
// and XLA cannot tell the two apart, and a bool program must never be read as
// an int1 one -- and uint1 to `ui1`, which VHLO has no spelling for (jax's
// serialization to the plugin fails before the module gets here).  What is
// left is the buffer: an S1/U1 array transfers in and out exactly like the
// i2/i4 grids (the VALUE in an int8/uint8, so -1 for an int1 one), and a
// program handed one of two or more elements fails its argument check, as it
// does on XLA:CPU (whose E0102 `RuntimeProgramInputMismatch` compares byte
// sizes; this plugin's own INVALID_ARGUMENT "argument i is s1[n], the
// program expects pred[n]" compares element types) -- except for the <= 1
// element case CPU's byte-size check lets through, which metal_executable.cc
// `int1_as_pred` copies.
struct EmulatedWire {
  const char* name;
  xla::PrimitiveType wire;
  int bits;
  const llvm::fltSemantics& (*sem)();
  bool integer;   // i4 / ui4 / i2 / ui2 / s1 / u1
  bool is_signed;
  bool wire_only = false;
};

const EmulatedWire kEmulated[] = {
    {"f8E4M3FN", xla::F8E4M3FN, 8, &llvm::APFloat::Float8E4M3FN, false, false},
    {"f8E5M2", xla::F8E5M2, 8, &llvm::APFloat::Float8E5M2, false, false},
    {"f8E4M3", xla::F8E4M3, 8, &llvm::APFloat::Float8E4M3, false, false},
    {"f8E3M4", xla::F8E3M4, 8, &llvm::APFloat::Float8E3M4, false, false},
    {"f8E8M0FNU", xla::F8E8M0FNU, 8, &llvm::APFloat::Float8E8M0FNU, false,
     false},
    {"f8E4M3B11FNUZ", xla::F8E4M3B11FNUZ, 8, &llvm::APFloat::Float8E4M3B11FNUZ,
     false, false},
    {"f8E5M2FNUZ", xla::F8E5M2FNUZ, 8, &llvm::APFloat::Float8E5M2FNUZ, false,
     false},
    {"f8E4M3FNUZ", xla::F8E4M3FNUZ, 8, &llvm::APFloat::Float8E4M3FNUZ, false,
     false},
    {"f6E2M3FN", xla::F6E2M3FN, 6, &llvm::APFloat::Float6E2M3FN, false, false},
    {"f6E3M2FN", xla::F6E3M2FN, 6, &llvm::APFloat::Float6E3M2FN, false, false},
    {"f4E2M1FN", xla::F4E2M1FN, 4, &llvm::APFloat::Float4E2M1FN, false, false},
    {"i4", xla::S4, 4, nullptr, true, true},
    {"ui4", xla::U4, 4, nullptr, true, false},
    {"i2", xla::S2, 2, nullptr, true, true},
    {"ui2", xla::U2, 2, nullptr, true, false},
    // Wire-only (see `wire_only`).  The names are placeholders that match no
    // MLIR spelling (TapeElementName never produces a parenthesis), so they
    // cannot be found by name anyway; `wire_only` is the belt to that
    // braces, should anyone rename them to the `i1` / `ui1` they stand for.
    {"s1(wire)", xla::S1, 1, nullptr, true, true, /*wire_only=*/true},
    {"u1(wire)", xla::U1, 1, nullptr, true, false, /*wire_only=*/true},
};
constexpr int kNumEmulated = sizeof(kEmulated) / sizeof(kEmulated[0]);

}  // namespace

int EmulatedKindOfName(const std::string& name) {
  for (int i = 0; i < kNumEmulated; i++)
    if (!kEmulated[i].wire_only && name == kEmulated[i].name) return i;
  return -1;
}

int EmulatedKindOfPrimitive(xla::PrimitiveType type) {
  for (int i = 0; i < kNumEmulated; i++)
    if (kEmulated[i].wire == type) return i;
  return -1;
}

int EmulatedBits(int kind) {
  if (kind < 0 || kind >= kNumEmulated) return 0;
  return kEmulated[kind].bits;
}

float EmulatedDecode(int kind, uint8_t code) {
  const EmulatedWire& w = kEmulated[kind];
  const uint8_t masked =
      w.bits >= 8 ? code : static_cast<uint8_t>(code & ((1u << w.bits) - 1));
  if (w.integer) {
    if (!w.is_signed) return static_cast<float>(masked);
    // Two's complement in the low `bits`: for i4 0x8..0xF are -8..-1, for
    // i2 0b10..0b11 are -2..-1, for int1 0b1 is -1 (ml_dtypes' own byte for
    // an int1 -1 is 0x01, and it reads any byte by its low bit).
    const int half = 1 << (w.bits - 1);
    return static_cast<float>(static_cast<int>(masked) >= half
                                  ? static_cast<int>(masked) - 2 * half
                                  : static_cast<int>(masked));
  }
  if (w.wire == xla::F8E8M0FNU) {
    // Exponent only, unsigned, no zero: code c is 2^(c-127) and 0xFF is the
    // single NaN.  APFloat carries the semantics but converting THROUGH it
    // returns an infinity for the NaN code, so the format is spelled out --
    // it is two lines and ml_dtypes, which is what the CPU backend's answers
    // come from, says exactly this.
    if (masked == 0xFF) return std::numeric_limits<float>::quiet_NaN();
    return std::ldexp(1.0f, static_cast<int>(masked) - 127);
  }
  llvm::APFloat v(w.sem(), llvm::APInt(w.bits, masked));
  bool lost = false;
  v.convert(llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven,
            &lost);
  return v.convertToFloat();
}

uint8_t EmulatedEncode(int kind, float value) {
  const EmulatedWire& w = kEmulated[kind];
  if (w.integer) {
    // `bits`-bit wrap, which is what the device-side grid already applied;
    // doing it again here is what keeps a value that never met the grid (a
    // host buffer built from a wider numpy array) honest.
    const int v = static_cast<int>(std::llrint(static_cast<double>(value)));
    return static_cast<uint8_t>(static_cast<unsigned>(v) &
                                ((1u << w.bits) - 1));
  }
  if (w.wire == xla::F8E8M0FNU) {
    // On the value's BITS (a host float is never flushed, so a subnormal
    // reaches the rule as itself).
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return E8m0Code(bits);
  }
  llvm::APFloat v(value);
  bool lost = false;
  if (std::isnan(value) &&
      w.sem().nonFiniteBehavior == llvm::fltNonfiniteBehavior::FiniteOnly) {
    // The OCP FP4/FP6 formats have no NaN to convert to, and ml_dtypes maps
    // one to a ZERO whose sign is the OPPOSITE of the NaN's (measured: +NaN
    // becomes -0, -NaN becomes +0).  Reproduced rather than reasoned about:
    // the CPU backend's answers come from that cast, and APFloat -- which
    // has no rule to follow here -- returns +0 for both.
    const bool neg = std::signbit(value);
    return neg ? 0u : static_cast<uint8_t>(1u << (w.bits - 1));
  }
  v.convert(w.sem(), llvm::APFloat::rmNearestTiesToEven, &lost);
  const llvm::APInt bits = v.bitcastToAPInt();
  return static_cast<uint8_t>(bits.getZExtValue() &
                              ((w.bits >= 8) ? 0xFFu : ((1u << w.bits) - 1)));
}

uint8_t E8m0Code(uint32_t u) {
  // The header has the rule; `u < 0x800000` is the zero exponent field, where
  // the rounding point moves from 1.5 * 2^k to just above 2^-127.
  if (u == 0 || u >= 0x7F400000u) return 0xFF;
  return static_cast<uint8_t>((u + (u < 0x800000u ? 0x3FFFFFu : 0x400000u)) >>
                              23);
}

bool EmulatedIsFloat(int kind) {
  return kind >= 0 && kind < kNumEmulated && !kEmulated[kind].integer;
}

namespace {

// One code's storage bits (`EmulatedDecodeTable`'s entry).
uint32_t DecodeBits(int kind, uint8_t code) {
  const EmulatedWire& w = kEmulated[kind];
  const uint8_t masked =
      w.bits >= 8 ? code : static_cast<uint8_t>(code & ((1u << w.bits) - 1));
  if (w.wire == xla::F8E8M0FNU) {
    // float32 storage; `EmulatedDecode` spells the format out (APFloat
    // returns an infinity for the NaN code), and a quiet +NaN is the NaN.
    if (masked == 0xFF) return 0x7FC00000u;
    const float f = EmulatedDecode(kind, masked);
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
  }
  llvm::APFloat v(w.sem(), llvm::APInt(w.bits, masked));
  if (v.isNaN()) {
    if (w.sem().nanEncoding == llvm::fltNanEncoding::NegativeZero)
      return 0xFE00u;  // ml_dtypes' answer for the one FNUZ NaN
    // IEEE-style NaNs and E4M3FN's S.1111.111: sign and mantissa field into
    // a float16 NaN's sign and top mantissa bits (E5M2's own rule).
    const int m =
        static_cast<int>(llvm::APFloat::semanticsPrecision(w.sem())) - 1;
    const uint32_t mant = masked & ((1u << m) - 1);
    const bool neg = ((masked >> (w.bits - 1)) & 1u) != 0;
    return (neg ? 0x8000u : 0u) | 0x7C00u | (mant << (10 - m));
  }
  // A value: exact in float16 for every grid stored there.
  bool lost = false;
  v.convert(llvm::APFloat::IEEEhalf(), llvm::APFloat::rmNearestTiesToEven,
            &lost);
  return static_cast<uint32_t>(v.bitcastToAPInt().getZExtValue());
}

// One float16 pattern's code (`EmulatedEncodeHalfTable`'s entry).
uint8_t EncodeHalfBits(int kind, uint16_t h) {
  const EmulatedWire& w = kEmulated[kind];
  const bool neg = (h & 0x8000u) != 0;
  const bool nan = (h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0;
  if (!nan || w.sem().nonFiniteBehavior ==
                  llvm::fltNonfiniteBehavior::FiniteOnly) {
    // The value, exactly as the host transfer has always encoded it (and the
    // FP4/FP6 NaN rule, which `EmulatedEncode` owns).
    llvm::APFloat f(llvm::APFloat::IEEEhalf(), llvm::APInt(16, h));
    bool lost = false;
    f.convert(llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven,
              &lost);
    float v = f.convertToFloat();
    // A NaN reaches the FP4/FP6 rule by its SIGN alone; spelled out rather
    // than left to what APFloat's quieting conversion keeps.
    if (nan)
      v = neg ? -std::numeric_limits<float>::quiet_NaN()
              : std::numeric_limits<float>::quiet_NaN();
    return EmulatedEncode(kind, v);
  }
  if (w.sem().nanEncoding == llvm::fltNanEncoding::NegativeZero) return 0x80;
  const int m =
      static_cast<int>(llvm::APFloat::semanticsPrecision(w.sem())) - 1;
  const uint8_t sign = neg ? static_cast<uint8_t>(1u << (w.bits - 1)) : 0;
  const uint8_t field = static_cast<uint8_t>((1u << (w.bits - 1)) - 1);
  if (w.sem().nanEncoding == llvm::fltNanEncoding::AllOnes)
    return static_cast<uint8_t>(sign | field);  // S.1111.111
  // IEEE-style: all-ones exponent, the payload's top bits as the mantissa,
  // the quiet bit when none of them survive (a zero mantissa is an infinity).
  uint32_t mant = (h & 0x03FFu) >> (10 - m);
  if (mant == 0) mant = 1u << (m - 1);
  const uint8_t exp_field = static_cast<uint8_t>(field & ~((1u << m) - 1));
  return static_cast<uint8_t>(sign | exp_field | mant);
}

}  // namespace

const std::vector<uint32_t>* EmulatedDecodeTable(int kind) {
  // Only the float grids have a decode table: an integer grid's sem() is
  // null, and its storage (int8/uint8) holds the value bits as they are.
  if (!EmulatedIsFloat(kind)) return nullptr;
  static std::once_flag once[kNumEmulated];
  static std::vector<uint32_t> tables[kNumEmulated];
  std::call_once(once[kind], [kind] {
    std::vector<uint32_t>& t = tables[kind];
    t.resize(256);
    for (int c = 0; c < 256; c++)
      t[static_cast<size_t>(c)] = DecodeBits(kind, static_cast<uint8_t>(c));
  });
  return &tables[kind];
}

const std::vector<uint8_t>* EmulatedEncodeHalfTable(int kind) {
  // ...nor an encode one, and f8E8M0FNU (float32 storage, no sign bit: the
  // NaN arm below would read its top bit as one) encodes by `E8m0Code`.
  if (!EmulatedIsFloat(kind) || kEmulated[kind].wire == xla::F8E8M0FNU)
    return nullptr;
  static std::once_flag once[kNumEmulated];
  static std::vector<uint8_t> tables[kNumEmulated];
  std::call_once(once[kind], [kind] {
    std::vector<uint8_t>& t = tables[kind];
    t.resize(65536);
    for (uint32_t h = 0; h < 65536; h++)
      t[h] = EncodeHalfBits(kind, static_cast<uint16_t>(h));
  });
  return &tables[kind];
}

std::optional<WireType> WireTypeOf(xla::PrimitiveType type) {
  // The emulated grids first: one wire byte per element (XLA's default layout
  // gives a sub-byte type a whole byte -- `primitive_util::ByteWidth` rounds
  // up and nothing sets `element_size_in_bits` here), decoded to a value in
  // the wider storage the device holds.
  if (int kind = EmulatedKindOfPrimitive(type); kind >= 0) {
    const mx::Dtype device =
        kEmulated[kind].integer
            ? (kEmulated[kind].is_signed ? mx::int8 : mx::uint8)
            : (type == xla::F8E8M0FNU ? mx::float32 : mx::float16);
    return WireType{device, 1, false, 1, kind};
  }
  switch (type) {
    case xla::PRED: return WireType{mx::bool_, 1, false, 1};
    case xla::S8:   return WireType{mx::int8, 1, false, 1};
    case xla::S16:  return WireType{mx::int16, 2, false, 1};
    case xla::S32:  return WireType{mx::int32, 4, false, 1};
    case xla::S64:  return WireType{mx::int64, 8, false, 1};
    case xla::U8:   return WireType{mx::uint8, 1, false, 1};
    case xla::U16:  return WireType{mx::uint16, 2, false, 1};
    case xla::U32:  return WireType{mx::uint32, 4, false, 1};
    case xla::U64:  return WireType{mx::uint64, 8, false, 1};
    case xla::F16:  return WireType{mx::float16, 2, false, 1};
    case xla::F32:  return WireType{mx::float32, 4, false, 1};
    // Metal has no doubles: an f64 buffer is STORED as f32 and widened back
    // on egress, which is the pass-through half of the STRICT policy.  An
    // f64 computation still declines -- the lowering finds no dtype code.
    case xla::F64:  return WireType{mx::float32, 8, true, 1};
    case xla::BF16: return WireType{mx::bfloat16, 2, false, 1};
    case xla::C64:  return WireType{mx::complex64, 8, false, 2};
    case xla::C128: return WireType{mx::complex64, 16, true, 2};
    default: return std::nullopt;
  }
}

std::optional<std::string> TapeElementName(mlir::Type type) {
  if (auto it = mlir::dyn_cast<mlir::IntegerType>(type)) {
    // StableHLO spells signed integers signless and unsigned ones unsigned;
    // a genuinely `si`-typed element is not something this backend has ever
    // seen, so it declines rather than being mapped to its signless twin.
    const unsigned w = it.getWidth();
    if (it.isSigned()) return std::nullopt;
    // `i1` is the predicate.  `ui1` is jnp.uint1, which no VHLO version
    // jaxlib serializes to can spell, so it has never reached this plugin;
    // should one ever arrive it declines, rather than being read as a pred.
    if (w == 1) {
      if (it.isUnsigned()) return std::nullopt;
      return std::string("i1");
    }
    if (w != 2 && w != 4 && w != 8 && w != 16 && w != 32 && w != 64)
      return std::nullopt;
    return absl::StrCat(it.isUnsigned() ? "ui" : "i", w);
  }
  // The emulated float grids, spelled out one by one for the reason this
  // whole function is spelled out: a type nobody has thought about must fall
  // out as nullopt rather than match by accident.
  if (mlir::isa<mlir::Float8E4M3FNType>(type)) return std::string("f8E4M3FN");
  if (mlir::isa<mlir::Float8E5M2Type>(type)) return std::string("f8E5M2");
  if (mlir::isa<mlir::Float8E4M3Type>(type)) return std::string("f8E4M3");
  if (mlir::isa<mlir::Float8E3M4Type>(type)) return std::string("f8E3M4");
  if (mlir::isa<mlir::Float8E8M0FNUType>(type))
    return std::string("f8E8M0FNU");
  if (mlir::isa<mlir::Float8E4M3B11FNUZType>(type))
    return std::string("f8E4M3B11FNUZ");
  if (mlir::isa<mlir::Float8E5M2FNUZType>(type))
    return std::string("f8E5M2FNUZ");
  if (mlir::isa<mlir::Float8E4M3FNUZType>(type))
    return std::string("f8E4M3FNUZ");
  if (mlir::isa<mlir::Float6E2M3FNType>(type)) return std::string("f6E2M3FN");
  if (mlir::isa<mlir::Float6E3M2FNType>(type)) return std::string("f6E3M2FN");
  if (mlir::isa<mlir::Float4E2M1FNType>(type)) return std::string("f4E2M1FN");
  if (mlir::isa<mlir::Float16Type>(type)) return std::string("f16");
  if (mlir::isa<mlir::BFloat16Type>(type)) return std::string("bf16");
  if (mlir::isa<mlir::Float32Type>(type)) return std::string("f32");
  if (mlir::isa<mlir::Float64Type>(type)) return std::string("f64");
  if (auto ct = mlir::dyn_cast<mlir::ComplexType>(type)) {
    if (mlir::isa<mlir::Float32Type>(ct.getElementType()))
      return std::string("complex<f32>");
    return std::nullopt;
  }
  return std::nullopt;
}

std::optional<int> TapeDtypeCode(mlir::Type type) {
  static const auto* codes = [] {
    auto* m = new absl::flat_hash_map<std::string, int>();
    for (const std::pair<std::string, int>& kv : dtype_codes())
      m->emplace(kv.first, kv.second);
    return m;
  }();
  std::optional<std::string> name = TapeElementName(type);
  if (!name.has_value()) return std::nullopt;
  auto it = codes->find(*name);
  if (it == codes->end()) return std::nullopt;
  return it->second;
}

std::optional<mx::Dtype> MxDtypeOf(mlir::Type type) {
  std::optional<int> code = TapeDtypeCode(type);
  if (!code.has_value()) return std::nullopt;
  return dtype_of(*code);
}

std::optional<xla::PrimitiveType> PrimitiveTypeOf(mlir::Type type) {
  std::optional<std::string> name = TapeElementName(type);
  if (!name.has_value()) return std::nullopt;
  const std::string& n = *name;
  if (n == "i1") return xla::PRED;
  if (n == "i8") return xla::S8;
  if (n == "i16") return xla::S16;
  if (n == "i32") return xla::S32;
  if (n == "i64") return xla::S64;
  if (n == "ui8") return xla::U8;
  if (n == "ui16") return xla::U16;
  if (n == "ui32") return xla::U32;
  if (n == "ui64") return xla::U64;
  if (n == "f16") return xla::F16;
  if (n == "f32") return xla::F32;
  if (n == "f64") return xla::F64;
  if (n == "bf16") return xla::BF16;
  if (n == "complex<f32>") return xla::C64;
  if (int kind = EmulatedKindOfName(n); kind >= 0) return kEmulated[kind].wire;
  return std::nullopt;
}

}  // namespace metaljax
