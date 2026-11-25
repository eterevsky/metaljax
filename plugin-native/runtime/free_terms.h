// What the memory governor sums as the machine's FREE pages -- the pure
// decision behind `read_machine` (memory.cc, whose comment block has the
// measurements), kept free of MLX, Mach and sysctl so `free_terms_test` can
// drive every branch on any machine.
//
// The kernel's free count is `host_statistics64`'s `free_count -
// speculative_count` (vm_stat's "Pages free"), which is rate-limited; the
// governor reads it LIVE as a sum of sysctls instead.  Which sysctls depends
// on the kernel:
//
//   - through Darwin 26: `vm.page_free_count` alone;
//   - Darwin 27+: that (the global free queue alone now) plus the per-CPU
//     free queues (`vm.page_free_cpu_count`) and, on memory-tagging hardware
//     (FEAT_MTE), four tag-storage classes (`vm.mte.*` below).
//
// One list serves every Darwin from 27 on (28 and later get 27's), and
// nothing checks it at run time (memory.cc says what that leaves unguarded).

#ifndef METALJAX_RUNTIME_FREE_TERMS_H_
#define METALJAX_RUNTIME_FREE_TERMS_H_

#include <string>
#include <vector>

namespace metaljax {
namespace free_terms {

inline constexpr const char* kBase = "vm.page_free_count";
inline constexpr const char* kCpu = "vm.page_free_cpu_count";
inline constexpr const char* kMte[4] = {
    "vm.mte.free.kernel_tagged",      // free kernel-tagged pages, global
    "vm.mte.free.cpu_kernel_tagged",  // ...and on the per-CPU queues
    "vm.mte.cell.inactive",           // free tag-storage cells
    "vm.mte.free.cpu_claimed",        // tag storage a CPU queue holds for data
};

struct Choice {
  std::vector<std::string> terms;   // the sysctls to sum, in order
  std::string warning;              // said once on stderr; empty: nothing
};

// `darwin_major`: kern.osrelease's major (0 when unknown).  `has_mte`: the
// machine has memory-tagging hardware (hw.optional.arm.FEAT_MTE*).
// `override_list`: METALJAX_MEM_FREE_SYSCTLS, comma-separated sysctl names
// that replace the choice below (empty: no override; a repeated name counts
// once, since a term summed twice reads free HIGH, the unsafe direction; an
// override with no readable name is said and the built-in list is used).
// `resolves(name)`: whether this kernel has that sysctl and it reads as a
// page count.
//
// A term the kernel lacks is left out of the sum; the sum then reads free
// LOW by whatever that term holds -- claimed high, METALJAX_MEM_SYS_MB and
// the free floor early: the safe direction.  It is said only where the term
// should exist: `vm.page_free_cpu_count` on Darwin 27+, a `vm.mte.*` on
// Darwin 27+ memory-tagging hardware, any name of an override.  Without
// FEAT_MTE the `vm.mte.*` terms are not read at all: there is no tag storage
// for them to count.
template <class Resolves>
Choice choose(int darwin_major, bool has_mte, const std::string& override_list,
              Resolves resolves) {
  Choice c;
  std::vector<std::string> missing;
  auto seen = [&](const std::string& name) {
    for (const std::string& t : c.terms)
      if (t == name) return true;
    for (const std::string& m : missing)
      if (m == name) return true;
    return false;
  };
  auto add = [&](const std::string& name) {
    if (seen(name)) return;
    if (resolves(name.c_str())) {
      c.terms.push_back(name);
    } else {
      missing.push_back(name);
    }
  };
  auto built_in = [&] {
    add(kBase);
    if (darwin_major >= 27) {
      add(kCpu);
      if (has_mte)
        for (const char* name : kMte) add(name);
    }
  };
  const char* why = "this kernel should have";
  std::string unusable;   // an override that named nothing readable
  if (!override_list.empty()) {
    size_t at = 0;
    while (at <= override_list.size()) {
      size_t end = override_list.find(',', at);
      if (end == std::string::npos) end = override_list.size();
      std::string name = override_list.substr(at, end - at);
      while (!name.empty() && name.front() == ' ') name.erase(0, 1);
      while (!name.empty() && name.back() == ' ') name.pop_back();
      if (!name.empty()) add(name);
      at = end + 1;
    }
    if (c.terms.empty()) {
      // Nothing to sum would switch the live reading off altogether (the
      // rate-limited copy, a second late: the overshoot class the live
      // reading replaced), so the built-in list is used instead.
      unusable = "memory governor: METALJAX_MEM_FREE_SYSCTLS names no "
                 "readable free-page sysctl (";
      for (size_t i = 0; i < missing.size(); i++)
        unusable += (i ? ", " : "") + missing[i];
      unusable += "); the built-in list is used";
      missing.clear();
      built_in();
    } else {
      why = "METALJAX_MEM_FREE_SYSCTLS names";
    }
  } else {
    built_in();
  }
  c.warning = unusable;
  if (!missing.empty()) {
    std::string names;
    for (const std::string& m : missing)
      names += (names.empty() ? "" : ", ") + m;
    c.warning += std::string(c.warning.empty() ? "" : "; ") +
                 "memory governor: the free-page sysctls " + why +
                 " are not all readable (" + names +
                 "); free pages counted there read as claimed, so "
                 "METALJAX_MEM_SYS_MB, the free floor and the squeeze line "
                 "act early by that many pages";
  }
  return c;
}

}  // namespace free_terms
}  // namespace metaljax

#endif  // METALJAX_RUNTIME_FREE_TERMS_H_
