/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#include "metal/metal_attempt.h"

#include <string>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "program.h"

namespace metaljax {

bool IsMachineRefusal(const std::exception& e) {
  const std::string msg = e.what();
  return is_resource_limit(e) || is_oom(e) ||
         msg.find("malloc]") != std::string::npos ||
         msg.find("Failed to make new command queue") != std::string::npos ||
         msg.find("Failed to create Metal shared event") != std::string::npos;
}

absl::Status MlxStatus(const char* what, const std::exception& e) {
  const std::string msg = e.what();
  if (IsMachineRefusal(e)) {
    return absl::ResourceExhaustedError(
        absl::StrCat("metaljax: ", what, ": ", msg));
  }
  return absl::InternalError(absl::StrCat("metaljax: ", what, ": ", msg));
}

absl::Status MlxFailure(const char* what, const std::exception& e) {
  retire_after_throw(what);
  return MlxStatus(what, e);
}

}  // namespace metaljax
