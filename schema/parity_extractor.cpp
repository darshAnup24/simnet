// Reference C++ context builder used for Python<->C++ parity tests.
// Reads a parity fixture (see schema/parity.py) and emits ML_SIZE floats.
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

#include "../sim/simnet_schema.h"

namespace ss = simnet_schema;

struct Entry {
  std::array<float, ss::kTdSize> f{};
  uint64_t pc = 0;
  int is_addr = 0;
  uint64_t addr = 0;
  uint64_t addr_end = 0;
  uint64_t iwalk[3] = {0, 0, 0};
  uint64_t dwalk[3] = {0, 0, 0};
};

static uint64_t get_line(uint64_t addr) { return addr & ~0x3FULL; }

static void update_conflict_bits(Entry &old_entry, const Entry &new_entry) {
  auto &f = old_entry.f;
  f[ss::ICACHE_LINE_CONFLICT] = (old_entry.pc == new_entry.pc) ? 1.0f : 0.0f;
  int iconflict = 0;
  for (int j = 0; j < 3; j++) {
    if (old_entry.iwalk[j] != 0 && old_entry.iwalk[j] == new_entry.iwalk[j])
      iconflict++;
  }
  f[ss::ICACHE_PAGE_CONFLICT] = static_cast<float>(iconflict);
  f[ss::DCACHE_ADDR_CONFLICT] =
      (new_entry.is_addr && old_entry.is_addr &&
       new_entry.addr_end >= old_entry.addr &&
       new_entry.addr <= old_entry.addr_end)
          ? 1.0f
          : 0.0f;
  f[ss::DCACHE_LINE_CONFLICT] =
      (new_entry.is_addr && old_entry.is_addr &&
       get_line(new_entry.addr) == get_line(old_entry.addr))
          ? 1.0f
          : 0.0f;
  int dconflict = 0;
  if (new_entry.is_addr && old_entry.is_addr) {
    for (int j = 0; j < 3; j++) {
      if (old_entry.dwalk[j] != 0 && old_entry.dwalk[j] == new_entry.dwalk[j])
        dconflict++;
    }
  }
  f[ss::DCACHE_PAGE_CONFLICT] = static_cast<float>(dconflict);
}

static bool read_entry(std::istream &in, Entry &e) {
  for (int i = 0; i < ss::kTdSize; i++) {
    double v;
    if (!(in >> v)) return false;
    e.f[i] = static_cast<float>(v);
  }
  double tail[10];
  for (int i = 0; i < 10; i++) {
    if (!(in >> tail[i])) return false;
  }
  e.pc = static_cast<uint64_t>(tail[0]);
  e.is_addr = static_cast<int>(tail[1]);
  e.addr = static_cast<uint64_t>(tail[2]);
  e.addr_end = static_cast<uint64_t>(tail[3]);
  for (int i = 0; i < 3; i++) e.iwalk[i] = static_cast<uint64_t>(tail[4 + i]);
  for (int i = 0; i < 3; i++) e.dwalk[i] = static_cast<uint64_t>(tail[7 + i]);
  return true;
}

int main(int argc, char **argv) {
  std::istream *in = &std::cin;
  std::ifstream file;
  if (argc > 1) {
    file.open(argv[1]);
    if (!file.is_open()) {
      std::cerr << "Cannot open fixture: " << argv[1] << "\n";
      return 2;
    }
    in = &file;
  }
  int n_rob = 0, n_sq = 0;
  double fetch_delta = 0.0;
  if (!(*in >> n_rob >> n_sq >> fetch_delta)) {
    std::cerr << "Bad fixture header\n";
    return 2;
  }
  if (n_rob < 0 || n_rob > ss::kRobSize || n_sq < 0 || n_sq > ss::kSqSize) {
    std::cerr << "Record counts exceed schema limits\n";
    return 2;
  }
  std::vector<Entry> rob(n_rob), sq(n_sq);
  for (int i = 0; i < n_rob; i++) {
    if (!read_entry(*in, rob[i])) {
      std::cerr << "Bad rob entry\n";
      return 2;
    }
  }
  for (int i = 0; i < n_sq; i++) {
    if (!read_entry(*in, sq[i])) {
      std::cerr << "Bad sq entry\n";
      return 2;
    }
  }

  // update_fetch_cycle
  if (fetch_delta != 0.0) {
    for (int i = 0; i + 1 < n_rob; i++)
      rob[i].f[ss::FETCH_LATENCY] += static_cast<float>(fetch_delta);
    for (int i = 0; i < n_sq; i++)
      sq[i].f[ss::FETCH_LATENCY] += static_cast<float>(fetch_delta);
  }

  std::vector<float> out(ss::kMlSize, 0.0f);
  int row = 0;
  if (n_rob > 0) {
    const Entry &new_entry = rob[n_rob - 1];
    // new instruction at slot 0
    for (int i = 0; i < ss::kTdSize; i++) out[i] = new_entry.f[i];
    row = 1;
    // older ROB entries, newest -> oldest
    for (int i = n_rob - 2; i >= 0 && row < ss::kContextSize; i--, row++) {
      update_conflict_bits(rob[i], new_entry);
      for (int k = 0; k < ss::kTdSize; k++)
        out[row * ss::kTdSize + k] = rob[i].f[k];
    }
    // SQ entries, newest -> oldest
    for (int i = n_sq - 1; i >= 0 && row < ss::kContextSize; i--, row++) {
      update_conflict_bits(sq[i], new_entry);
      for (int k = 0; k < ss::kTdSize; k++)
        out[row * ss::kTdSize + k] = sq[i].f[k];
    }
  }

  std::cout << std::setprecision(9);
  for (int i = 0; i < ss::kMlSize; i++) {
    if (i) std::cout << ' ';
    std::cout << out[i];
  }
  std::cout << '\n';
  return 0;
}
