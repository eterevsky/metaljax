/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

The serialized-executable codec (metal_serialize.h has the layout and the
order of the checks).

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#include "metal/metal_serialize.h"

#include <cstdint>
#include <cstring>
#include <string>

#include "absl/crc/crc32c.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"

namespace metaljax {
namespace {

void PutU32(std::string& out, uint32_t v) {
  for (int i = 0; i < 4; i++) out.push_back(static_cast<char>(v >> (8 * i)));
}
void PutU64(std::string& out, uint64_t v) {
  for (int i = 0; i < 8; i++) out.push_back(static_cast<char>(v >> (8 * i)));
}
uint32_t GetU32(absl::string_view b, size_t at) {
  uint32_t v = 0;
  for (int i = 0; i < 4; i++)
    v |= static_cast<uint32_t>(static_cast<unsigned char>(b[at + i])) << (8 * i);
  return v;
}
uint64_t GetU64(absl::string_view b, size_t at) {
  uint64_t v = 0;
  for (int i = 0; i < 8; i++)
    v |= static_cast<uint64_t>(static_cast<unsigned char>(b[at + i])) << (8 * i);
  return v;
}

uint32_t Crc(absl::string_view bytes) {
  return static_cast<uint32_t>(absl::ComputeCrc32c(bytes));
}

constexpr absl::string_view kPrefix = "metaljax: serialized executable ";

}  // namespace

std::string EncodeExecutable(absl::string_view identity,
                             absl::string_view options,
                             absl::string_view module,
                             absl::string_view signature) {
  std::string out;
  out.reserve(kSerializedHeader + identity.size() + options.size() +
              module.size() + signature.size());
  out.append(kSerializedMagic.data(), kSerializedMagic.size());
  PutU32(out, kSerializedFormat);
  PutU32(out, 0);  // flags
  PutU32(out, 0);  // CRC, written below
  PutU32(out, static_cast<uint32_t>(identity.size()));
  PutU64(out, options.size());
  PutU64(out, module.size());
  PutU64(out, signature.size());
  out.append(identity.data(), identity.size());
  out.append(options.data(), options.size());
  out.append(module.data(), module.size());
  out.append(signature.data(), signature.size());
  const uint32_t crc = Crc(absl::string_view(out).substr(24));
  for (int i = 0; i < 4; i++) out[16 + i] = static_cast<char>(crc >> (8 * i));
  return out;
}

absl::StatusOr<SerializedParts> DecodeExecutable(absl::string_view blob,
                                                 absl::string_view identity) {
  if (blob.size() < kSerializedMagic.size() ||
      blob.substr(0, kSerializedMagic.size()) != kSerializedMagic) {
    return absl::InvalidArgumentError(absl::StrCat(
        kPrefix, "refused: these ", blob.size(),
        " bytes are not a metaljax executable (no MJXEXEC magic)"));
  }
  if (blob.size() < 12) {
    return absl::DataLossError(absl::StrCat(
        kPrefix, "refused: truncated inside its header (", blob.size(),
        " bytes)"));
  }
  const uint32_t format = GetU32(blob, 8);
  if (format != kSerializedFormat) {
    return absl::FailedPreconditionError(absl::StrCat(
        kPrefix, "refused: written in format ", format,
        "; this build of metaljax reads format ", kSerializedFormat,
        " only.  Compile the program again."));
  }
  if (blob.size() < kSerializedHeader) {
    return absl::DataLossError(absl::StrCat(
        kPrefix, "refused: truncated inside its header (", blob.size(), " of ",
        kSerializedHeader, " header bytes)"));
  }
  const uint32_t flags = GetU32(blob, 12);
  if (flags != 0) {
    return absl::FailedPreconditionError(absl::StrCat(
        kPrefix, "refused: it sets flags 0x", absl::Hex(flags),
        " this build does not know"));
  }
  const uint32_t crc = GetU32(blob, 16);
  // Summed one at a time against what is left, so no length -- however
  // large a corrupt one claims to be -- can wrap the total.
  const uint64_t lens[4] = {GetU32(blob, 20), GetU64(blob, 24),
                            GetU64(blob, 32), GetU64(blob, 40)};
  const uint64_t body = blob.size() - kSerializedHeader;
  uint64_t declared = 0;
  bool over = false;
  for (uint64_t len : lens) {
    if (len > body - declared) {
      over = true;
      break;
    }
    declared += len;
  }
  if (over) {
    return absl::DataLossError(absl::StrCat(
        kPrefix, "refused: truncated (", blob.size(),
        " bytes; its header declares more)"));
  }
  if (declared != body) {
    return absl::DataLossError(absl::StrCat(
        kPrefix, "refused: ", body - declared,
        " trailing bytes past what its header declares"));
  }
  if (lens[0] > kMaxIdentity) {
    return absl::DataLossError(absl::StrCat(
        kPrefix, "refused: an identity of ", lens[0], " bytes (at most ",
        kMaxIdentity, ")"));
  }
  if (lens[1] > kMaxOptions) {
    return absl::DataLossError(absl::StrCat(
        kPrefix, "refused: compile options of ", lens[1], " bytes (at most ",
        kMaxOptions, ")"));
  }
  if (lens[3] > kMaxSignature) {
    return absl::DataLossError(absl::StrCat(
        kPrefix, "refused: a signature of ", lens[3], " bytes (at most ",
        kMaxSignature, ")"));
  }
  if (Crc(blob.substr(24)) != crc) {
    return absl::DataLossError(
        absl::StrCat(kPrefix, "refused: corrupt (CRC-32C mismatch)"));
  }
  SerializedParts parts;
  size_t at = kSerializedHeader;
  absl::string_view* views[4] = {&parts.identity, &parts.options,
                                 &parts.module, &parts.signature};
  for (int i = 0; i < 4; i++) {
    *views[i] = blob.substr(at, static_cast<size_t>(lens[i]));
    at += static_cast<size_t>(lens[i]);
  }
  if (parts.module.substr(0, kMlirBytecodeMagic.size()) !=
      kMlirBytecodeMagic) {
    return absl::DataLossError(absl::StrCat(
        kPrefix, "refused: its program is not MLIR bytecode"));
  }
  for (char c : parts.signature) {
    if (c != '\n' && (c < 0x20 || c > 0x7e)) {
      return absl::DataLossError(absl::StrCat(
          kPrefix, "refused: its signature is not printable text"));
    }
  }
  if (parts.identity != identity) {
    return absl::FailedPreconditionError(absl::StrCat(
        kPrefix, "refused: written by another build (",
        EscapeForStatus(parts.identity, 256), "); this is ",
        EscapeForStatus(identity, 256),
        ".  A serialized executable loads only into the metaljax build that "
        "wrote it: compile the program again."));
  }
  return parts;
}

uint64_t StoredOptionsBudget(const ProgramRanks& ranks) {
  uint64_t budget = uint64_t{64} << 10;
  for (const std::vector<int64_t>* side : {&ranks.arguments, &ranks.results})
    for (int64_t rank : *side)
      budget += 256 + 32 * static_cast<uint64_t>(rank < 0 ? 0 : rank);
  return budget;
}

std::string EscapeForStatus(absl::string_view text, size_t max) {
  std::string out;
  const absl::string_view shown = text.substr(0, max);
  out.reserve(shown.size() + 16);
  for (char ch : shown) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c == '\n' || (c >= 0x20 && c < 0x7f)) {
      out.push_back(ch);
    } else {
      absl::StrAppend(&out, "\\x", absl::Hex(c, absl::kZeroPad2));
    }
  }
  if (text.size() > max)
    absl::StrAppend(&out, "... (", text.size() - max, " more bytes)");
  return out;
}

absl::Status EscapedStatus(const absl::Status& status) {
  if (status.ok()) return status;
  return absl::Status(status.code(), EscapeForStatus(status.message()));
}

}  // namespace metaljax
