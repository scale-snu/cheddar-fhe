#pragma once

#include "core/Execution.h"

#include "common/Basic.cuh"
#include "common/ConstantMemory.cuh"

namespace cheddar {
namespace kernel {

struct BConvConfig {
  static constexpr int kUnrollNumber = 4;
  static constexpr int kLimbBatching = 3;
  static constexpr int kNumThreadsX = 64;
  static constexpr int kNumThreadsY = 4;
  static constexpr int kMaxNumAccum = 4;
  static_assert(kMaxNumAccum % kNumThreadsY == 0);
};

__device__ __inline__ void CenterBConvAccumulator(int64_t& value, uint32_t q) {
  // For |value| < 3/2 * period, map into [-period/2, period/2).
  const int64_t period = static_cast<int64_t>(q) << 32;
  if (value < 0) value += period;
  if (value >= (period >> 1)) value -= period;
}

template <typename word, bool reduce_intermediate>
__global__ void ModSwitchMatrixMult(word *dst, const word *primes,
                                    const make_signed_t<word> *inv_primes,
                                    const int src_len, const int dst_len,
                                    const int skip_start, const int skip_end,
                                    const make_signed_t<word> *src,
                                    const make_signed_t<word> *bconv_table) {
  using C = BConvConfig;
  // Load bconv_table into shared memory
  using signed_word = make_signed_t<word>;
  using signed_d_word = make_signed_double_word_t<word>;

  extern __shared__ char __smem[];
  int log_degree = cm_log_degree();

  // Both input residues and the double-Montgomery table are centered.
  // Setup proves a table-wide bound before selecting the no-reduction path.
  signed_word *bconv_vector = reinterpret_cast<signed_word *>(__smem);
  int bconv_vector_size = src_len * (C::kLimbBatching * C::kNumThreadsY);

  signed_word *poly_frag = bconv_vector + bconv_vector_size;

  // Loading bconv table into shared memory
  int thread_idx_flattened = threadIdx.x + threadIdx.y * C::kNumThreadsX;
  int block_offset = blockIdx.y * bconv_vector_size;
  int bconv_table_size = src_len * dst_len;
  for (int i = thread_idx_flattened; i < bconv_vector_size;
       i += (C::kNumThreadsX * C::kNumThreadsY)) {
    int bconv_table_index = i + block_offset;
    if (bconv_table_index < bconv_table_size) {
      bconv_vector[i] = bconv_table[bconv_table_index];
    }
  }
  // __syncthreads();

  // Precomputation of offset for src & bconv_vector
  int degree_index =
      blockIdx.x * (C::kNumThreadsX * C::kUnrollNumber) + threadIdx.x * C::kUnrollNumber;
  src += degree_index;
  bconv_vector += src_len * threadIdx.y * C::kLimbBatching;
  poly_frag += threadIdx.x * C::kUnrollNumber;

  // Actual accumulation
  // Each thread is in charge of computing C::kLimbBatching x C::kUnrollNumber
  // submatrix of dst
  signed_d_word accum[C::kLimbBatching][C::kUnrollNumber] = {0};
  signed_word reg_poly[C::kUnrollNumber];
  int dst_y_position =
      blockIdx.y * (C::kLimbBatching * C::kNumThreadsY) + threadIdx.y * C::kLimbBatching;

  word reg_primes[C::kLimbBatching];
  signed_word reg_inv_primes[C::kLimbBatching];
  for (int i = 0; i < C::kLimbBatching; i++) {
    int prime_index = dst_y_position + i;
    if (prime_index >= dst_len) break;

    if (prime_index >= skip_start) {
      prime_index += (skip_end - skip_start);
    }
    reg_primes[i] = basic::StreamingLoadConst(primes + prime_index);
    reg_inv_primes[i] = basic::StreamingLoadConst(inv_primes + prime_index);
  }

  for (int i = 0; i < src_len; i += C::kMaxNumAccum) {
    // 1. Load (C::kNumThreadsX * C::kUnrollNumber) x C::kMaxNumAccum chunk from memory
    // and store it in shared memory (poly_frag)
    if (i > 0)
      __syncthreads();  // works like a lock_acquire (we don't need to lock
                        // until reading __smem)
#pragma unroll
    for (int j = 0; j < (C::kMaxNumAccum / C::kNumThreadsY); j++) {
      int y_pos = j * C::kNumThreadsY + threadIdx.y;
      if (i + y_pos >= src_len) break;
      basic::VectorizedMove<signed_word, C::kUnrollNumber>(
          poly_frag + y_pos * (C::kNumThreadsX * C::kUnrollNumber),
          src + (y_pos << log_degree));
    }
    __syncthreads();  // works like a lock_release

    // 2. Perform actual matrix multiplication
    for (int j = 0; j < C::kMaxNumAccum; j++) {
      if (i + j >= src_len) break;

      basic::VectorizedMove<signed_word, C::kUnrollNumber>(
          reg_poly, poly_frag + j * (C::kUnrollNumber * C::kNumThreadsX));
      for (int k = 0; k < C::kLimbBatching; k++) {
        if (dst_y_position + k >= dst_len) break;  // out of bounds
        signed_word bconv_const = bconv_vector[src_len * k];
#pragma unroll
        for (int l = 0; l < C::kUnrollNumber; l++) {
          accum[k][l] += basic::detail::__mult_wide(reg_poly[l], bconv_const);
        }
      }
      // BConv vector offset: i * C::kMaxNumAccum + j
      bconv_vector += 1;
    }

    // The fallback recenters every tile, including a partial final tile.
    if constexpr (std::is_same_v<word, uint32_t> && reduce_intermediate) {
      for (int k = 0; k < C::kLimbBatching; k++) {
        if (dst_y_position + k >= dst_len) break;
#pragma unroll
        for (int l = 0; l < C::kUnrollNumber; l++) {
          CenterBConvAccumulator(accum[k][l], reg_primes[k]);
        }
      }
    }

    // src offset: i * C::kMaxNumAccum * degree
    src += (C::kMaxNumAccum << log_degree);
  }

  for (int k = 0; k < C::kLimbBatching; k++) {
    int prime_index = dst_y_position + k;
    if (dst_y_position + k >= dst_len) break;  // out of bound
    if (prime_index >= skip_start) {
      prime_index += (skip_end - skip_start);
    }
    word prime = reg_primes[k];
    signed_word inv_prime = reg_inv_primes[k];
    word res_tmp[C::kUnrollNumber];
#pragma unroll
    for (int l = 0; l < C::kUnrollNumber; l++) {
      if constexpr (std::is_same_v<word, uint32_t> && !reduce_intermediate) {
        // |accum| < 3/2 * q * 2^32 by the setup check. One final correction
        // establishes the existing Montgomery input range [-q*2^31, q*2^31).
        CenterBConvAccumulator(accum[k][l], prime);
      }
      res_tmp[l] = basic::ReduceMontgomery(accum[k][l], prime, inv_prime);
    }
    basic::VectorizedMove<word, C::kUnrollNumber>(
        dst + (prime_index << log_degree) + degree_index, res_tmp);
  }
}

// Dispatch once per conversion. The hot loop has no runtime policy branch.
template <typename word>
inline void LaunchModSwitchMatrixMult(
    word* dst, const word* primes, const make_signed_t<word>* inv_primes,
    int degree, int src_len, int dst_len, int skip_start, int skip_end,
    const make_signed_t<word>* src, const make_signed_t<word>* table,
    bool skip_reduction) {
  using C = BConvConfig;
  if (dst_len == 0) return;
  dim3 grid(degree / C::kUnrollNumber / C::kNumThreadsX,
            (dst_len + C::kLimbBatching * C::kNumThreadsY - 1) /
                (C::kLimbBatching * C::kNumThreadsY));
  dim3 block(C::kNumThreadsX, C::kNumThreadsY);
  int shared = (src_len * C::kLimbBatching * C::kNumThreadsY +
                C::kMaxNumAccum * C::kUnrollNumber * C::kNumThreadsX) *
               sizeof(make_signed_t<word>);
  if constexpr (std::is_same_v<word, uint32_t>) {
    if (!skip_reduction) {
      ModSwitchMatrixMult<word, true><<<grid, block, shared, gpu::stream()>>>(
          dst, primes, inv_primes, src_len, dst_len, skip_start, skip_end, src, table);
      return;
    }
  }
  // The existing 64-bit path already uses 128-bit accumulators without
  // intermediate reductions; do not instantiate a second kernel for it.
  ModSwitchMatrixMult<word, false><<<grid, block, shared, gpu::stream()>>>(
      dst, primes, inv_primes, src_len, dst_len, skip_start, skip_end, src, table);
}

}  // namespace kernel
}  // namespace cheddar
