#pragma once

#include <functional>

#include "core/Execution.h"

namespace cheddar::gpu {

/**
 * @brief Captures GPU operations for repeated execution using CUDA Graphs.
 *
 * Prepare input/output buffers, keys and constants before capture, and keep
 * their addresses stable across replays. Allocations made inside capture must
 * also be released inside it; copy results into the prepared output buffers.
 * Capture requires exclusive use of the device's current RMM resource while
 * recording; other CPU threads must not allocate on that device concurrently.
 * Graph objects own their CUDA handles and cannot be copied or moved.
 */
class Graph {
 private:
  int device_ = -1;
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t executable_ = nullptr;
  cudaEvent_t completion_ = nullptr;
  bool launched_ = false;

  void Reset() noexcept;

 public:
  Graph() = default;
  ~Graph();
  Graph(const Graph &) = delete;
  Graph &operator=(const Graph &) = delete;

  /**
   * @brief Record GPU operations without executing their kernels.
   *
   * @param function Function that submits the GPU operations to capture.
   */
  void Capture(const std::function<void()> &function);

  /**
   * @brief Launch the captured graph on the given stream.
   *
   * @param target Stream used to order the graph execution.
   */
  void Launch(cudaStream_t target = gpu::stream());

  /**
   * @brief Wait for the most recent launch to finish.
   */
  void Synchronize() const;
};

}  // namespace cheddar::gpu
