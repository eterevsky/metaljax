// The serialized-executable codec (metal_serialize.h) on its own: a round
// trip returns the parts; every truncation length, every single flipped byte,
// a wrong magic, another format, unknown flags, another identity, trailing
// bytes and a declared length of 2^60 are each refused with their own status
// code -- and nothing is allocated from a declared length (the parts are
// views; a 2^60 length that were trusted would crash or throw here).

#include "metal/metal_serialize.h"

#include <cstdint>
#include <cstdio>
#include <string>

#include "absl/status/status.h"
#include "absl/strings/match.h"

namespace mj = metaljax;

namespace {

int g_failed = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    g_failed++;
  }
}

const std::string kId = "metaljax-exec test-identity";

std::string Sample() {
  std::string module(mj::kMlirBytecodeMagic);
  for (int i = 0; i < 3000; i++) module.push_back(static_cast<char>(i * 7));
  return mj::EncodeExecutable(kId, std::string("opts\0x", 6), module,
                              "sig: f32[4]");
}

void PutU64At(std::string& b, size_t at, uint64_t v) {
  for (int i = 0; i < 8; i++) b[at + i] = static_cast<char>(v >> (8 * i));
}

}  // namespace

int main() {
  const std::string blob = Sample();

  // Round trip.
  {
    auto parts = mj::DecodeExecutable(blob, kId);
    check(parts.ok(), "round trip decodes");
    if (parts.ok()) {
      check(parts->identity == kId, "identity");
      check(parts->options == std::string("opts\0x", 6), "options (with NUL)");
      check(parts->module.size() == 3004, "module size");
      check(parts->signature == "sig: f32[4]", "signature");
    }
    check(mj::EncodeExecutable(kId, "a", "b", "c") ==
              mj::EncodeExecutable(kId, "a", "b", "c"),
          "encoding is deterministic");
    auto empty = mj::DecodeExecutable(
        mj::EncodeExecutable(kId, "", mj::kMlirBytecodeMagic, ""), kId);
    check(empty.ok(), "empty parts round trip");
  }

  // Every truncation.
  int trunc = 0;
  for (size_t n = 0; n < blob.size(); n++) {
    auto r = mj::DecodeExecutable(absl::string_view(blob).substr(0, n), kId);
    const bool want_magic = n < 8;
    const bool ok = !r.ok() &&
                    (want_magic ? absl::IsInvalidArgument(r.status())
                                : absl::IsDataLoss(r.status()));
    if (!ok) {
      check(false, "truncated at " + std::to_string(n) + ": " +
                       r.status().ToString());
    }
    trunc++;
  }
  std::printf("truncations checked: %d\n", trunc);

  // Every single flipped byte: refused, never accepted.
  int flips = 0;
  for (size_t i = 0; i < blob.size(); i++) {
    std::string b = blob;
    b[i] = static_cast<char>(b[i] ^ 0x5a);
    auto r = mj::DecodeExecutable(b, kId);
    if (r.ok()) check(false, "flip at " + std::to_string(i) + " accepted");
    // Where the flip lands decides the code.
    if (!r.ok()) {
      bool code_ok;
      if (i < 8) code_ok = absl::IsInvalidArgument(r.status());
      else if (i < 16) code_ok = absl::IsFailedPrecondition(r.status());
      else code_ok = absl::IsDataLoss(r.status());
      if (!code_ok)
        check(false, "flip at " + std::to_string(i) + ": " +
                         r.status().ToString());
    }
    flips++;
  }
  std::printf("flips checked: %d\n", flips);

  // Wrong magic.
  {
    auto r = mj::DecodeExecutable("PK\x03\x04 not ours at all, long enough "
                                  "to have a header of 48 bytes ......",
                                  kId);
    check(absl::IsInvalidArgument(r.status()) &&
              absl::StrContains(r.status().message(), "not a metaljax"),
          "wrong magic: " + r.status().ToString());
  }
  // Another format (a newer writer).
  {
    std::string b = blob;
    b[8] = 2;
    auto r = mj::DecodeExecutable(b, kId);
    check(absl::IsFailedPrecondition(r.status()) &&
              absl::StrContains(r.status().message(), "format 2"),
          "format 2: " + r.status().ToString());
  }
  // Unknown flags.
  {
    std::string b = blob;
    b[12] = 1;
    auto r = mj::DecodeExecutable(b, kId);
    check(absl::IsFailedPrecondition(r.status()) &&
              absl::StrContains(r.status().message(), "flags"),
          "flags: " + r.status().ToString());
  }
  // Another build: a well-formed blob, another identity.
  {
    const std::string other =
        mj::EncodeExecutable("metaljax-exec another-build", "o",
                             mj::kMlirBytecodeMagic, "s");
    auto r = mj::DecodeExecutable(other, kId);
    check(absl::IsFailedPrecondition(r.status()) &&
              absl::StrContains(r.status().message(), "another build") &&
              absl::StrContains(r.status().message(), "another-build"),
          "foreign identity: " + r.status().ToString());
  }
  // Trailing bytes.
  {
    auto r = mj::DecodeExecutable(blob + "xx", kId);
    check(absl::IsDataLoss(r.status()) &&
              absl::StrContains(r.status().message(), "trailing"),
          "trailing: " + r.status().ToString());
  }
  // Huge declared lengths, each field (no allocation, no wrap).
  for (size_t at : {24u, 32u, 40u}) {
    for (uint64_t v : {uint64_t{1} << 60, ~uint64_t{0}, ~uint64_t{0} - 47}) {
      std::string b = blob;
      PutU64At(b, at, v);
      auto r = mj::DecodeExecutable(b, kId);
      check(absl::IsDataLoss(r.status()),
            "length " + std::to_string(v) + " at " + std::to_string(at) +
                ": " + r.status().ToString());
    }
  }
  // The caps, each with its own refusal (the declared lengths are real).
  {
    const std::string bc(mj::kMlirBytecodeMagic);
    auto r = mj::DecodeExecutable(
        mj::EncodeExecutable(kId, std::string(mj::kMaxOptions + 1, 'o'), bc,
                             "s"),
        kId);
    check(absl::IsDataLoss(r.status()) &&
              absl::StrContains(r.status().message(), "compile options of"),
          "options over the cap: " + r.status().ToString());
    r = mj::DecodeExecutable(
        mj::EncodeExecutable(kId, "o", bc,
                             std::string(mj::kMaxSignature + 1, 's')),
        kId);
    check(absl::IsDataLoss(r.status()) &&
              absl::StrContains(r.status().message(), "a signature of"),
          "signature over the cap: " + r.status().ToString());
    const std::string long_id(4097, 'i');
    r = mj::DecodeExecutable(mj::EncodeExecutable(long_id, "o", bc, "s"),
                             long_id);
    check(absl::IsDataLoss(r.status()) &&
              absl::StrContains(r.status().message(), "an identity of 4097"),
          "identity of 4097 bytes: " + r.status().ToString());
    // At the caps exactly: accepted.
    r = mj::DecodeExecutable(
        mj::EncodeExecutable(kId, std::string(mj::kMaxOptions, 'o'), bc,
                             std::string(mj::kMaxSignature, 's')),
        kId);
    check(r.ok(), "at the caps: " + r.status().ToString());
  }
  // The module must be bytecode; the signature printable ASCII.
  {
    auto r = mj::DecodeExecutable(
        mj::EncodeExecutable(kId, "o", "module { }", "s"), kId);
    check(absl::IsDataLoss(r.status()) &&
              absl::StrContains(r.status().message(), "not MLIR bytecode"),
          "text module: " + r.status().ToString());
    r = mj::DecodeExecutable(
        mj::EncodeExecutable(kId, "o", mj::kMlirBytecodeMagic, "in 0: \xff"),
        kId);
    check(absl::IsDataLoss(r.status()) &&
              absl::StrContains(r.status().message(), "not printable"),
          "non-ASCII signature: " + r.status().ToString());
  }
  // A foreign identity with raw bytes is shown escaped.
  {
    const std::string bad("id\xff\x01\n", 5);
    auto r = mj::DecodeExecutable(
        mj::EncodeExecutable(bad, "o", mj::kMlirBytecodeMagic, "s"), kId);
    check(absl::IsFailedPrecondition(r.status()) &&
              absl::StrContains(r.status().message(), "id\\xff\\x01"),
          "escaped identity: " + r.status().ToString());
    for (char c : r.status().message()) {
      if (c != '\n' && (c < 0x20 || c > 0x7e)) {
        check(false, "unescaped byte in a refusal");
        break;
      }
    }
  }
  // EscapeForStatus bounds its output.
  {
    const std::string e = mj::EscapeForStatus(std::string(10000, '\xfe'));
    check(e.size() < 2048 * 4 + 64 && absl::StrContains(e, "more bytes"),
          "escape bound: " + std::to_string(e.size()));
  }

  // The order of the checks (metal_serialize.h's table): a blob that fails
  // two of them is refused by the earlier one.
  {
    const std::string bc(mj::kMlirBytecodeMagic);
    const std::string good = mj::EncodeExecutable(kId, "o", bc, "s");
    auto with = [&](std::string b, size_t at, uint32_t v) {
      for (int i = 0; i < 4; i++) b[at + i] = static_cast<char>(v >> (8 * i));
      return b;
    };
    auto expect = [&](const std::string& blob, absl::StatusCode code,
                      absl::string_view text, const std::string& what) {
      auto r = mj::DecodeExecutable(blob, kId);
      check(r.status().code() == code &&
                absl::StrContains(r.status().message(), text),
            "order, " + what + ": " + r.status().ToString());
    };
    // Bad format, and short of the 48-byte header: the format first.
    expect(with(good, 8, 2).substr(0, 20),
           absl::StatusCode::kFailedPrecondition, "format 2",
           "format before the 48-byte header");
    // 12 bytes, good format: truncated inside the header.
    expect(good.substr(0, 12), absl::StatusCode::kDataLoss,
           "truncated inside its header", "header");
    // Bad flags and a bad CRC: the flags.
    expect(with(with(good, 12, 1), 16, 0), absl::StatusCode::kFailedPrecondition,
           "flags", "flags before the CRC");
    // Bad flags and trailing bytes: the flags.
    expect(with(good, 12, 1) + "x", absl::StatusCode::kFailedPrecondition,
           "flags", "flags before the lengths");
    // Over the identity cap with a bad CRC: the cap.
    {
      std::string b = mj::EncodeExecutable(std::string(4097, 'i'), "o", bc,
                                           "s");
      expect(with(b, 16, 0), absl::StatusCode::kDataLoss, "an identity of",
             "identity cap before the CRC");
    }
    // Over the options cap with a bad CRC: the cap.
    {
      std::string b = mj::EncodeExecutable(
          kId, std::string(mj::kMaxOptions + 1, 'o'), bc, "s");
      expect(with(b, 16, 0), absl::StatusCode::kDataLoss, "compile options of",
             "options cap before the CRC");
    }
    // A text module with a bad CRC: the CRC.
    expect(with(mj::EncodeExecutable(kId, "o", "module {}", "s"), 16, 0),
           absl::StatusCode::kDataLoss, "corrupt", "CRC before bytecode");
    // A text module and a non-printable signature: the bytecode.
    expect(mj::EncodeExecutable(kId, "o", "module {}", "\x01"),
           absl::StatusCode::kDataLoss, "not MLIR bytecode",
           "bytecode before the signature");
    // A non-printable signature from another build: the signature.
    expect(mj::EncodeExecutable("another", "o", bc, "\x01"),
           absl::StatusCode::kDataLoss, "not printable",
           "signature before the identity");
  }
  // The options budget grows with the program.
  {
    mj::ProgramRanks none;
    mj::ProgramRanks two{{1, 2}, {0}};
    check(mj::StoredOptionsBudget(none) == 65536, "budget of nothing");
    check(mj::StoredOptionsBudget(two) == 65536 + 3 * 256 + 32 * 3,
          "budget of 2 args + 1 result");
  }

  if (g_failed) {
    std::printf("%d FAILED\n", g_failed);
    return 1;
  }
  std::printf("all passed\n");
  return 0;
}
