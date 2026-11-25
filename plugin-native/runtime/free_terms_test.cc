// free_terms.h's decision, every branch, on any machine: which sysctls the
// memory governor sums as free (memory.cc `read_machine`) on Darwin 26, on
// Darwin 27 with and without memory-tagging hardware, with terms missing and
// under METALJAX_MEM_FREE_SYSCTLS -- and when it says so.

#include "free_terms.h"

#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace ft = metaljax::free_terms;

namespace {

int g_failed = 0;

void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) g_failed++;
}

using Names = std::vector<std::string>;

// A kernel that has exactly `have`.
ft::Choice pick(int major, bool mte, const std::string& ovr, const Names& have) {
  const std::set<std::string> h(have.begin(), have.end());
  return ft::choose(major, mte, ovr,
                    [&](const char* n) { return h.count(n) != 0; });
}

const Names kAll27 = {"vm.page_free_count",
                      "vm.page_free_cpu_count",
                      "vm.mte.free.kernel_tagged",
                      "vm.mte.free.cpu_kernel_tagged",
                      "vm.mte.cell.inactive",
                      "vm.mte.free.cpu_claimed"};

bool has(const std::string& s, const std::string& sub) {
  return s.find(sub) != std::string::npos;
}

void terms() {
  // Darwin 26: page_free_count alone, whatever else exists, nothing said.
  auto c = pick(26, true, "", kAll27);
  check(c.terms == Names{"vm.page_free_count"} && c.warning.empty(),
        "Darwin 26: vm.page_free_count alone, silent");
  c = pick(0, true, "", kAll27);   // kern.osrelease unreadable
  check(c.terms == Names{"vm.page_free_count"} && c.warning.empty(),
        "unknown Darwin: vm.page_free_count alone, silent");

  // Darwin 27 on memory-tagging hardware (the M5): all six, silent.
  c = pick(27, true, "", kAll27);
  check(c.terms == kAll27 && c.warning.empty(),
        "Darwin 27, FEAT_MTE: the six terms, silent");
  c = pick(28, true, "", kAll27);
  check(c.terms == kAll27, "Darwin 28, FEAT_MTE: the six terms");

  // Darwin 27 without memory tagging (M1-M4): the per-CPU queue is still
  // summed; the vm.mte.* names are not read and not missed -- whether or not
  // the kernel has them.
  c = pick(27, false, "", {"vm.page_free_count", "vm.page_free_cpu_count"});
  check(c.terms == Names({"vm.page_free_count", "vm.page_free_cpu_count"}) &&
            c.warning.empty(),
        "Darwin 27, no FEAT_MTE, no vm.mte.*: two terms, silent");
  c = pick(27, false, "", kAll27);
  check(c.terms == Names({"vm.page_free_count", "vm.page_free_cpu_count"}) &&
            c.warning.empty(),
        "Darwin 27, no FEAT_MTE, vm.mte.* present: still two terms, silent");

  // One tag-storage term missing on MTE hardware: the rest are summed (the
  // per-CPU queue included), and only the missing one is named.
  Names some = kAll27;
  some.erase(some.begin() + 4);   // vm.mte.cell.inactive
  c = pick(27, true, "", some);
  check(c.terms == some, "Darwin 27, FEAT_MTE, one vm.mte.* missing: the "
                         "other five summed");
  check(has(c.warning, "vm.mte.cell.inactive") &&
            !has(c.warning, "vm.page_free_cpu_count") &&
            !has(c.warning, "kernel_tagged") && has(c.warning, "early"),
        "...and only the missing one is named, as an early reading");

  // The per-CPU queue missing on 27: said, whatever the hardware.
  c = pick(27, false, "", {"vm.page_free_count"});
  check(c.terms == Names{"vm.page_free_count"} &&
            has(c.warning, "vm.page_free_cpu_count"),
        "Darwin 27, no FEAT_MTE, per-CPU queue missing: said");

  // The override replaces the list on any Darwin: a repeated name counts
  // once, blanks and spaces are dropped, a missing name is said and skipped.
  c = pick(26, false, " vm.page_free_count, vm.mte.cell.inactive,,"
                      "vm.mte.cell.inactive ", kAll27);
  check(c.terms == Names({"vm.page_free_count", "vm.mte.cell.inactive"}) &&
            c.warning.empty(),
        "override: replaces the list, a repeat counts once, silent when all "
        "resolve");
  c = pick(27, true, "vm.page_free_count,vm.no.such", kAll27);
  check(c.terms == Names{"vm.page_free_count"} &&
            has(c.warning, "METALJAX_MEM_FREE_SYSCTLS") &&
            has(c.warning, "vm.no.such"),
        "override: a missing name is skipped and said");

  // An override that names nothing readable: said, the built-in list used.
  c = pick(27, true, "vm.no.such, ,", kAll27);
  check(c.terms == kAll27 && has(c.warning, "METALJAX_MEM_FREE_SYSCTLS") &&
            has(c.warning, "vm.no.such") && has(c.warning, "built-in"),
        "override with no readable name: said, the built-in list is used");
  c = pick(26, false, " , ", kAll27);
  check(c.terms == Names{"vm.page_free_count"} && has(c.warning, "built-in"),
        "override of separators only: said, the built-in list is used");
}

}  // namespace

int main() {
  terms();
  std::printf("%d failed\n", g_failed);
  return g_failed ? 1 : 0;
}
