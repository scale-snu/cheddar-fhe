#pragma once

#include <type_traits>

#include "core/Execution.h"

#include "common/Basic.cuh"
#include "common/ConstantMemory.cuh"

namespace cheddar {
namespace kernel {

// Bounded by-value descriptors avoid temporary GPU pointer tables and copies.
constexpr int kFusedMaxGS = 8;
constexpr int kFusedMaxBS = 8;
constexpr int kBSGSMaxBS = 32;
constexpr int kBSGSMaxPlaintexts = 128;
constexpr int kFusedMaxKM = 4;
constexpr int kSplitMaxKM = 16;
constexpr int kHoistBlockSize = 256;

template <typename word>
struct BSPointers {
  const word *modup[kSplitMaxKM]{};
  const word *key_b[kFusedMaxBS][kSplitMaxKM]{};
  const word *key_a[kFusedMaxBS][kSplitMaxKM]{};
  word *dst_b[kFusedMaxBS]{};
  word *dst_a[kFusedMaxBS]{};
  int key_extra[kFusedMaxBS]{};
  uint32_t galois[kFusedMaxBS]{};
};

template <typename word>
struct GSPointers {
  int log_stride = 0;
  const word *baby_b[kFusedMaxBS]{};
  const word *baby_a[kFusedMaxBS]{};
  const word *plaintext[kFusedMaxGS][kFusedMaxBS]{};
  word *dst_b[kFusedMaxGS]{};
  word *dst_a[kFusedMaxGS]{};
};

template <typename word>
struct BSGSPointers {
  int log_stride = 0;
  const word *modup[kFusedMaxKM]{};
  const word *key_b[kBSGSMaxBS * kFusedMaxKM]{};
  const word *key_a[kBSGSMaxBS * kFusedMaxKM]{};
  const word *plaintext[kBSGSMaxPlaintexts]{};
  word *dst_b[kFusedMaxGS]{};
  word *dst_a[kFusedMaxGS]{};
  int key_extra[kBSGSMaxBS]{};
  uint32_t galois[kBSGSMaxBS]{};
};

// Descriptors must also fit the 4KiB kernel-argument limit of older
// supported GPUs.
static_assert(sizeof(BSPointers<uint64_t>) + 128 < 4096);
static_assert(sizeof(GSPointers<uint64_t>) + 128 < 4096);
static_assert(sizeof(BSGSPointers<uint64_t>) + 128 < 4096);

// Adjacent lane groups represent the same coefficients and different GS tiles.
// For fused key switching, group zero produces each BS result once and shuffles
// distribute it. Per-thread state is bounded by the GS tile, independent of BS.
struct HoistWarpTile {
  int index;
  int group;
  int source_lane;

  __device__ explicit HoistWarpTile(bool split_warp) {
    constexpr int log_warp_size = 5;
    constexpr int warp_mask = (1 << log_warp_size) - 1;
    const int log_lanes = log_warp_size - static_cast<int>(split_warp);
    const int mask = (1 << log_lanes) - 1;
    const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    source_lane = threadIdx.x & mask;
    index = ((global_thread >> log_warp_size) << log_lanes) + source_lane;
    group = (threadIdx.x & warp_mask) >> log_lanes;
  }

  template <typename word>
  __device__ word Broadcast(word value) const {
    if constexpr (sizeof(word) == 8) {
      return static_cast<word>(__shfl_sync(
          0xffffffffu, static_cast<unsigned long long>(value), source_lane));
    } else {
      return __shfl_sync(0xffffffffu, value, source_lane);
    }
  }
};

template <typename word>
__global__ void BSFusedKernel(
    const BSPointers<word> ptrs, int num_digits, int num_rotations,
    const word *primes, const make_signed_t<word> *inv_primes, int num_q,
    const word *pseudo_b) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int log_degree = cm_log_degree();
  const int prime_index = i >> log_degree;
  const int limb_offset = prime_index << log_degree;
  const uint32_t reversed =
      basic::BitReverse(i - limb_offset, log_degree + 1) + 1;
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const auto montgomery = basic::StreamingLoadConst(inv_primes + prime_index);
  const word b = prime_index < num_q ? pseudo_b[i] : 0;
  for (int r = 0; r < num_rotations; ++r) {
    const int dst = limb_offset + basic::BitReverse(
        reversed * ptrs.galois[r] - 1, log_degree + 1);
    const int key_index = i + (prime_index >= num_q ? ptrs.key_extra[r] : 0);
    word result_b = 0;
    word result_a = 0;
    for (int k = 0; k < num_digits; ++k) {
      // Cache the ModUp input reused by the other rotations in this batch.
      const word a = ptrs.modup[k][i];
      const word kb = basic::StreamingLoad(ptrs.key_b[r][k] + key_index);
      const word ka = basic::StreamingLoad(ptrs.key_a[r][k] + key_index);
      result_b = basic::Add(result_b,
          basic::MultMontgomery(a, kb, prime, montgomery), prime);
      result_a = basic::Add(result_a,
          basic::MultMontgomery(a, ka, prime, montgomery), prime);
    }
    ptrs.dst_b[r][dst] = basic::Add(result_b, b, prime);
    ptrs.dst_a[r][dst] = result_a;
  }
}

template <typename word>
__device__ word LoadHoistPlaintext(const word *src, int index, int log_stride) {
  // Packed values are reused by neighboring coefficients; preserve them in L1.
  if (log_stride != 0) return src[index >> log_stride];
  return basic::StreamingLoad(src + index);
}

template <typename word, int GSPerLane>
__global__ void GSFusedKernel(
    const GSPointers<word> ptrs, int num_bs, int num_gs, bool accumulate,
    const word *primes, const make_signed_t<word> *inv_primes, bool split_warp) {
  const HoistWarpTile tile(split_warp);
  const int i = tile.index;
  const int prime_index = i >> cm_log_degree();
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const auto montgomery = basic::StreamingLoadConst(inv_primes + prime_index);
  word sums_b[GSPerLane]{};
  word sums_a[GSPerLane]{};
  for (int b = 0; b < num_bs; ++b) {
    word baby_b = 0;
    word baby_a = 0;
    // These inputs are already materialized. Repeated lane addresses are
    // coalesced by the load path; no producer branch or shuffle is needed.
    if (ptrs.baby_b[b] != nullptr) {
      baby_b = ptrs.baby_b[b][i];
      baby_a = ptrs.baby_a[b][i];
    }
#pragma unroll
    for (int g = 0; g < GSPerLane; ++g) {
      const int giant = tile.group * GSPerLane + g;
      if (giant >= num_gs) continue;
      const word *pt = ptrs.plaintext[giant][b];
      if (pt == nullptr) continue;
      const word m = LoadHoistPlaintext(pt, i, ptrs.log_stride);
      sums_b[g] = basic::Add(sums_b[g],
          basic::MultMontgomery(baby_b, m, prime, montgomery), prime);
      sums_a[g] = basic::Add(sums_a[g],
          basic::MultMontgomery(baby_a, m, prime, montgomery), prime);
    }
  }
#pragma unroll
  for (int g = 0; g < GSPerLane; ++g) {
    const int giant = tile.group * GSPerLane + g;
    if (giant >= num_gs) continue;
    if (accumulate) {
      sums_b[g] = basic::Add(sums_b[g], ptrs.dst_b[giant][i], prime);
      sums_a[g] = basic::Add(sums_a[g], ptrs.dst_a[giant][i], prime);
    }
    ptrs.dst_b[giant][i] = sums_b[g];
    ptrs.dst_a[giant][i] = sums_a[g];
  }
}

// Stream one BS result directly into a fixed-size GS accumulator tile.
// A full warp assigns all GS outputs for one coefficient to the same lane.
// With split warps, every lane participates in the BS broadcast.
template <typename word, int GSPerLane, bool FullWarp>
__global__ void BSGSFusedKernel(
    const BSGSPointers<word> ptrs, int num_bs, int num_gs, int num_digits,
    const word *primes, const make_signed_t<word> *inv_primes, int num_q,
    const word *pseudo_b, const word *zero_a, bool split_warp) {
  const HoistWarpTile tile(!FullWarp && split_warp);
  const int i = tile.index;
  word sums_b[GSPerLane]{};
  word sums_a[GSPerLane]{};
  const int log_degree = cm_log_degree();
  const int prime_index = i >> log_degree;
  const int limb_offset = prime_index << log_degree;
  const uint32_t reversed =
      basic::BitReverse(i - limb_offset, log_degree + 1) + 1;
  const word prime = basic::StreamingLoadConst(primes + prime_index);
  const auto montgomery = basic::StreamingLoadConst(inv_primes + prime_index);

  for (int b = 0; b < num_bs; ++b) {
    word result_b = 0;
    word result_a = 0;
    if (tile.group == 0) {
      if (ptrs.key_a[b * kFusedMaxKM] == nullptr) {
        result_b = pseudo_b[i];
        result_a = zero_a[i];
      } else {
        const int src = limb_offset + basic::BitReverse(
            reversed * ptrs.galois[b] - 1, log_degree + 1);
        const int key_index =
            src + (prime_index >= num_q ? ptrs.key_extra[b] : 0);
        for (int k = 0; k < num_digits; ++k) {
          // ModUp is reused across rotations. Streaming/evict-first loads here
          // discard useful data while the one-use key/plaintext streams advance.
          const word a = ptrs.modup[k][src];
          const int key = b * kFusedMaxKM + k;
          const word kb = basic::StreamingLoad(ptrs.key_b[key] + key_index);
          const word ka = basic::StreamingLoad(ptrs.key_a[key] + key_index);
          result_b = basic::Add(result_b,
              basic::MultMontgomery(a, kb, prime, montgomery), prime);
          result_a = basic::Add(result_a,
              basic::MultMontgomery(a, ka, prime, montgomery), prime);
        }
        if (prime_index < num_q) {
          result_b = basic::Add(result_b, pseudo_b[src], prime);
        }
      }
    }
    if constexpr (!FullWarp) {
      result_b = tile.Broadcast(result_b);
      result_a = tile.Broadcast(result_a);
    }
#pragma unroll
    for (int g = 0; g < GSPerLane; ++g) {
      const int giant = tile.group * GSPerLane + g;
      if (giant >= num_gs) continue;
      const word *pt = ptrs.plaintext[b * num_gs + giant];
      if (pt == nullptr) continue;
      const word m = LoadHoistPlaintext(pt, i, ptrs.log_stride);
      sums_b[g] = basic::Add(sums_b[g],
          basic::MultMontgomery(result_b, m, prime, montgomery), prime);
      sums_a[g] = basic::Add(sums_a[g],
          basic::MultMontgomery(result_a, m, prime, montgomery), prime);
    }
  }
#pragma unroll
  for (int g = 0; g < GSPerLane; ++g) {
    const int giant = tile.group * GSPerLane + g;
    if (giant >= num_gs) continue;
    ptrs.dst_b[giant][i] = sums_b[g];
    ptrs.dst_a[giant][i] = sums_a[g];
  }
}

template <typename word>
void LaunchBSFused(const BSPointers<word> &ptrs, int num_digits,
                   int num_rotations, const word *primes,
                   const make_signed_t<word> *inv_primes, int num_q,
                   const word *pseudo_b, int total_size) {
  const int grid = total_size / kHoistBlockSize;
  BSFusedKernel<word><<<grid, kHoistBlockSize, 0, gpu::stream()>>>(
      ptrs, num_digits, num_rotations, primes, inv_primes, num_q, pseudo_b);
}

// Select one of two fixed GS tiles. At most two lane groups share each BS;
// making the tile smaller would reduce registers but serialize more BS work.
template <typename word>
void LaunchGSFused(const GSPointers<word> &ptrs, int num_bs, int num_gs,
                   bool accumulate, const word *primes,
                   const make_signed_t<word> *inv_primes, int total_size) {
  const bool split_warp = num_gs > 2;
  const int blocks = total_size / kHoistBlockSize;
  const int grid = split_warp ? 2 * blocks : blocks;
  if (num_gs <= 4) {
    GSFusedKernel<word, 2><<<grid, kHoistBlockSize, 0, gpu::stream()>>>(
        ptrs, num_bs, num_gs, accumulate, primes, inv_primes, split_warp);
  } else {
    GSFusedKernel<word, 4><<<grid, kHoistBlockSize, 0, gpu::stream()>>>(
        ptrs, num_bs, num_gs, accumulate, primes, inv_primes, split_warp);
  }
}

template <typename word>
void LaunchBSGSFused(const BSGSPointers<word> &ptrs, int num_bs, int num_gs,
                     int num_digits, const word *primes,
                     const make_signed_t<word> *inv_primes, int num_q,
                     const word *pseudo_b, const word *zero_a, int total_size) {
  const int blocks = total_size / kHoistBlockSize;
  if constexpr (std::is_same_v<word, uint32_t>) {
    const auto stream = gpu::stream();
    // Use the smallest accumulator tile that fits the GS outputs.
    if (num_gs <= 2) {
      BSGSFusedKernel<word, 2, true><<<blocks, kHoistBlockSize, 0, stream>>>(
          ptrs, num_bs, num_gs, num_digits, primes, inv_primes, num_q, pseudo_b,
          zero_a, /*split_warp=*/false);
    } else if (num_gs <= 4) {
      BSGSFusedKernel<word, 4, true><<<blocks, kHoistBlockSize, 0, stream>>>(
          ptrs, num_bs, num_gs, num_digits, primes, inv_primes, num_q, pseudo_b,
          zero_a, /*split_warp=*/false);
    } else {
      BSGSFusedKernel<word, kFusedMaxGS, true>
          <<<blocks, kHoistBlockSize, 0, stream>>>(
            ptrs, num_bs, num_gs, num_digits, primes, inv_primes, num_q,
            pseudo_b, zero_a, /*split_warp=*/false);
    }
  } else {
    const bool split_warp = num_gs > 2;
    const int grid = split_warp ? 2 * blocks : blocks;
    if (num_gs <= 4) {
      BSGSFusedKernel<word, 2, false>
          <<<grid, kHoistBlockSize, 0, gpu::stream()>>>(
              ptrs, num_bs, num_gs, num_digits, primes, inv_primes, num_q,
              pseudo_b, zero_a, split_warp);
    } else {
      BSGSFusedKernel<word, 4, false>
          <<<grid, kHoistBlockSize, 0, gpu::stream()>>>(
              ptrs, num_bs, num_gs, num_digits, primes, inv_primes, num_q,
              pseudo_b, zero_a, split_warp);
    }
  }
}

// A change at index i is compatible with 2^s-sized constant runs exactly when
// i is divisible by 2^s. A run may span one entire RNS limb.
template <typename word>
__global__ void FindPlaintextCompressionLog(const word *src, int size,
                                           int log_degree,
                                           uint32_t *common_log) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  int valid_log = log_degree;
  if (i < size && (i & ((1 << log_degree) - 1)) != 0 && src[i] != src[i - 1]) {
    valid_log = __ffs(i) - 1;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    const int other = __shfl_down_sync(0xffffffffu, valid_log, offset);
    valid_log = valid_log < other ? valid_log : other;
  }
  if ((threadIdx.x & 31) == 0 && valid_log < log_degree) {
    atomicMin(common_log, static_cast<uint32_t>(valid_log));
  }
}

template <typename word>
__global__ void PackPlaintext(word *dst, const word *src, int size, int log) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) dst[i] = src[i << log];
}

}  // namespace kernel
}  // namespace cheddar
