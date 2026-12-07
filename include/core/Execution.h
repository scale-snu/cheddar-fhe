#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <functional>

namespace cheddar::gpu {

// Assigned stream, or the legacy stream outside parallel work and capture.
cudaStream_t stream() noexcept;

/**
 * @brief Prepare four CUDA streams and their synchronization events.
 *
 * Each CPU thread uses one CUDA device after initialization. Repeated calls
 * on the same thread and device reuse the prepared resources.
 */
void InitializeStreams();

namespace detail {

// First prepared stream; InitializeStreams() must have been called.
cudaStream_t GetPrimaryStream() noexcept;

// Select the stream returned by gpu::stream() on this CPU thread.
void SetStream(cudaStream_t target) noexcept;

}  // namespace detail

/**
 * @brief Submit independent indexed tasks to CUDA streams from one CPU thread.
 *
 * Up to four streams share the tasks. Nested regions execute a regular loop
 * on the current stream. Tasks must use stream() and write to disjoint buffers.
 * GPU dependencies order preceding and subsequent work without waiting on the
 * CPU. Each calling thread prepares its own resources as needed.
 *
 * @param task_count Number of tasks.
 * @param function Callback invoked once for each index in [0, task_count).
 */
void parallel_for(std::size_t task_count,
                  const std::function<void(std::size_t)> &function);

/**
 * @brief Submit independent callbacks using the same rules as parallel_for().
 */
template <typename... Functions>
void parallel(Functions &&...functions) {
  const std::array<std::function<void()>, sizeof...(Functions)> tasks{
      std::ref(functions)...};
  parallel_for(tasks.size(), [&](std::size_t i) { tasks[i](); });
}

}  // namespace cheddar::gpu
