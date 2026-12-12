#pragma once
#include <cstdint>

#define __aicore__
#define __gm__

inline uint64_t cycle = 0;
inline auto asc_get_system_cycle() { return ++cycle; }
inline int64_t asc_load_dev(const int64_t* ptr) { return *ptr; }
inline void asc_store_dev(int64_t* ptr, int64_t value) { *ptr = value; }
