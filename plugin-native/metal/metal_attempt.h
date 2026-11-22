/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

What MLX throws at a PJRT entry point, as a status.

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#ifndef METALJAX_PLUGIN_NATIVE_METAL_METAL_ATTEMPT_H_
#define METALJAX_PLUGIN_NATIVE_METAL_METAL_ATTEMPT_H_

#include <exception>
#include <utility>

#include "absl/status/status.h"

namespace metaljax {

// What MLX threw at an entry point, as a status instead of an exception
// crossing the PJRT C API (XLA's pjrt_c_api_wrapper_impl does not catch: in
// jaxlib it surfaces as a bare Python RuntimeError, in another embedder it is
// std::terminate).  Metal's live-buffer limit (`is_resource_limit`), an
// allocation MLX could not make ("[malloc] Unable to allocate", a buffer over
// the device's maximum, newBuffer refused by the machine), a command queue
// Metal would not make ("[metal::CommandEncoder] Failed to make new command
// queue.": the device refusing a kernel object, the same class as a refused
// newBuffer), a shared event Metal would not make ("[Event::Event] Failed to
// create Metal shared event.": the same class, and met far more often --
// every eval makes one) and a governor refusal (`is_oom`) are
// RESOURCE_EXHAUSTED -- the machine saying no, the no-panic contract's
// acceptable outcome -- and anything else is INTERNAL.  The message is
// "metaljax: <what>: <MLX's text>".
//
// The mapping alone, for a failure that evaluated nothing: a thread's first
// bind (metal_stream.cc `BindThread`), which only makes a stream.  Work that
// may have ENCODED something goes through `MlxFailure` instead.
//
// Where each text is thrown in the vendored MLX (vendor/0.32.4, the same
// texts as in vendor/0.32.0): "[metal::malloc] Resource limit (N) exceeded."
// and "[metal::malloc] Attempting to allocate N bytes which is greater than
// the maximum allowed buffer size" by the Metal allocator's `malloc`
// (backend/metal/allocator.cpp), "[malloc] Unable to allocate N bytes." there
// too when newBuffer returns nil, and "[metal::CommandEncoder] Failed to make
// new command queue." by the CommandEncoder's constructor
// (backend/metal/device.cpp), which a new stream makes, and "[Event::Event]
// Failed to create Metal shared event." by the Metal EventImpl's constructor
// (backend/metal/event.cpp) when newSharedEvent returns nil -- which every
// `eval` meets first: eval_impl makes its synchronizer's Event before it
// builds the tape (mlx/transforms.cpp), so a refusal there encodes nothing
// and leaves the outputs unscheduled, and the same eval asked again (once
// Metal makes events) computes them.  An async_eval's event for a second
// stream, and a Fence when MLX's fast fence is off (backend/metal/fence.cpp),
// make one inside the tape loop instead, where the eval's own cleanup
// (below) runs first.  Only the live-buffer limit is cleared and retried BY
// ITS TEXT (program.cc `run_recovering`'s rungs, metal_client.cc
// CompileAndLoad's second lowering).  The ladders that retire what failed
// do not tell a refusal apart, though: a failure of any text inside
// `run_recovering` on a compiled program retires that program's compiled
// graph for good and reruns it eagerly (which meets the same refusal while
// Metal still refuses), and a generated kernel's first settle that fails is
// retired the same way (runtime/msl.cc) -- a refused event or queue there
// costs the program its fast path, not its answer.  The no-copy wrap of
// a host block (`make_buffer`) does not throw: refused, it returns an empty
// buffer and MLX falls back to `malloc`.  A failed eval's own cleanup
// (mlx/transforms.cpp, #3675/#4556 + fork branch 29) commits and waits on
// the streams it touched before it rethrows, and when that commit finds a
// command buffer failed on the device, THAT failure propagates instead of
// the original ("[METAL] Command buffer execution failed: ..."): a device
// failure, INTERNAL here, whatever the eval first met.
absl::Status MlxStatus(const char* what, const std::exception& e);

// The rule `MlxStatus` maps by, alone: is what MLX threw the machine saying
// no (RESOURCE_EXHAUSTED) rather than a failure of the work?  Shared with the
// compile's mapper (metal_lowering.cc `LoweringFailure`), which keeps its own
// prefix and tells a host callback's failure apart first.
bool IsMachineRefusal(const std::exception& e);

// What MLX threw out of an entry point's own MLX work, as `MlxStatus` maps
// it -- after first RETIRING what a failed eval left encoded in this
// thread's open command buffer (program.h `retire_after_throw`), so the next
// eval on the stream does not append to it and nothing frees what it
// references.  On the v0.32.4 MLX a throwing `eval` has already committed
// and waited on the streams it touched (its cleanup, above), so after an
// eval the retire finds nothing open: it commits two empty command buffers
// and waits for them (program.h `retire_failed_eval`), on the failure path
// only, and stays for what throws outside an eval's cleanup.  The caller is bound (its stream is the one retired) and
// holds the submission lock (every entry point here does), and keeps what
// the failed work encoded for alive across this call where it can.  MLX
// already gave its cache back before it raised the limit (allocator.cpp
// malloc), so there is nothing to clear and retry here.
//
// Only an entry point's failure path calls this; it is out of line so that
// the try/catch around the work (`Attempted`) adds nothing to the path that
// succeeds but the unwind table.
absl::Status MlxFailure(const char* what, const std::exception& e);

// `f()`, with whatever it throws turned into a status by `MlxFailure`.  The
// work is inlined (a template, no std::function): what succeeds costs what it
// cost unguarded.
template <typename F>
absl::Status Attempted(const char* what, F&& f) {
  try {
    std::forward<F>(f)();
  } catch (const std::exception& e) {
    return MlxFailure(what, e);
  }
  return absl::OkStatus();
}

}  // namespace metaljax

#endif  // METALJAX_PLUGIN_NATIVE_METAL_METAL_ATTEMPT_H_
