#include "core/Execution.h"

#include <algorithm>
#include <array>
#include <exception>
#include <memory>
#include <string>

#include "common/Assert.h"

namespace cheddar::gpu {
namespace {

constexpr int kStreamCount = 4;

void Check(cudaError_t error) {
  if (error != cudaSuccess)
    Fail(std::string("CUDA execution: ") + cudaGetErrorString(error));
}

struct StreamPool {
  int device = 0;
  std::array<cudaStream_t, kStreamCount> streams{};
  std::array<cudaEvent_t, kStreamCount> done{};
  cudaEvent_t fork = nullptr;

  StreamPool() {
    Check(cudaGetDevice(&device));
    Check(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
    for (std::size_t i = 0; i < streams.size(); ++i) {
      Check(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
      Check(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
    }
  }
  ~StreamPool() {
    int previous = device;
    cudaGetDevice(&previous);
    cudaSetDevice(device);
    for (std::size_t i = 0; i < streams.size(); ++i) {
      cudaEventDestroy(done[i]);
      cudaStreamDestroy(streams[i]);
    }
    cudaEventDestroy(fork);
    cudaSetDevice(previous);
  }
};

thread_local std::unique_ptr<StreamPool> stream_pool;
thread_local cudaStream_t current_stream = cudaStreamLegacy;
thread_local bool in_parallel = false;

}  // namespace

cudaStream_t stream() noexcept { return current_stream; }

void InitializeStreams() {
  int device;
  Check(cudaGetDevice(&device));
  if (!stream_pool) stream_pool = std::make_unique<StreamPool>();
  AssertTrue(stream_pool->device == device,
             "Only one CUDA device per CPU thread is supported");
}

namespace detail {

cudaStream_t GetPrimaryStream() noexcept { return stream_pool->streams[0]; }

void SetStream(cudaStream_t target) noexcept { current_stream = target; }

}  // namespace detail

void parallel_for(std::size_t task_count,
                  const std::function<void(std::size_t)> &function) {
  if (task_count <= 1 || in_parallel) {
    for (std::size_t i = 0; i < task_count; ++i) function(i);
    return;
  }
  if (!stream_pool) InitializeStreams();
  auto &pool = *stream_pool;
  const auto parent = current_stream;
  const auto worker_count = std::min(task_count, pool.streams.size());
  Check(cudaEventRecord(pool.fork, parent));
  for (std::size_t i = 0; i < worker_count; ++i)
    if (pool.streams[i] != parent)
      Check(cudaStreamWaitEvent(pool.streams[i], pool.fork, 0));

  std::exception_ptr error;
  in_parallel = true;
  try {
    for (std::size_t i = 0; i < task_count; ++i) {
      current_stream = pool.streams[i % worker_count];
      function(i);
    }
  } catch (...) {
    error = std::current_exception();
  }
  current_stream = parent;
  in_parallel = false;

  // Join submitted work before propagating a callback exception.
  for (std::size_t i = 0; i < worker_count; ++i) {
    if (pool.streams[i] == parent) continue;
    Check(cudaEventRecord(pool.done[i], pool.streams[i]));
    Check(cudaStreamWaitEvent(parent, pool.done[i], 0));
  }
  if (error) std::rethrow_exception(error);
}

}  // namespace cheddar::gpu
