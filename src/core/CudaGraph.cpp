#include "core/CudaGraph.h"

#include <exception>
#include <rmm/mr/device/cuda_async_view_memory_resource.hpp>
#include <rmm/mr/device/per_device_resource.hpp>
#include <string>

#include "common/Assert.h"

namespace cheddar::gpu {
namespace {

void Check(cudaError_t error) {
  if (error != cudaSuccess)
    Fail(std::string("CUDA graph: ") + cudaGetErrorString(error));
}

}  // namespace

Graph::~Graph() { Reset(); }

void Graph::Capture(const std::function<void()> &function) {
  const auto previous_stream = stream();
  AssertTrue(
      previous_stream == cudaStreamLegacy,
      "Graph capture must start outside parallel regions and other captures");
  Reset();
  InitializeStreams();
  Check(cudaGetDevice(&device_));
  Check(cudaEventCreateWithFlags(&completion_, cudaEventDisableTiming));
  cudaMemPool_t pool;
  Check(cudaDeviceGetDefaultMemPool(&pool, device_));
  rmm::mr::cuda_async_view_memory_resource memory_resource(pool);
  const auto origin = detail::GetPrimaryStream();
  auto *previous_resource =
      rmm::mr::set_current_device_resource(&memory_resource);
  Check(cudaStreamBeginCapture(origin, cudaStreamCaptureModeThreadLocal));
  detail::SetStream(origin);
  std::exception_ptr error;
  try {
    function();
  } catch (...) {
    error = std::current_exception();
  }
  rmm::mr::set_current_device_resource(previous_resource);
  detail::SetStream(previous_stream);
  auto status = cudaStreamEndCapture(origin, &graph_);
  if (error) std::rethrow_exception(error);
  Check(status);
  Check(cudaGraphInstantiateWithFlags(&executable_, graph_, 0));
}

void Graph::Launch(cudaStream_t target) {
  AssertTrue(executable_ != nullptr, "Graph is not captured");
  int device;
  Check(cudaGetDevice(&device));
  AssertTrue(device == device_, "Graph launched on a different CUDA device");
  Check(cudaGraphLaunch(executable_, target));
  Check(cudaEventRecord(completion_, target));
  launched_ = true;
}

void Graph::Synchronize() const {
  if (launched_) Check(cudaEventSynchronize(completion_));
}

void Graph::Reset() noexcept {
  if (device_ < 0) return;
  int previous = device_;
  cudaGetDevice(&previous);
  cudaSetDevice(device_);
  if (launched_) cudaEventSynchronize(completion_);
  if (executable_) cudaGraphExecDestroy(executable_);
  if (graph_) cudaGraphDestroy(graph_);
  if (completion_) cudaEventDestroy(completion_);
  cudaSetDevice(previous);
  device_ = -1;
  graph_ = nullptr;
  executable_ = nullptr;
  completion_ = nullptr;
  launched_ = false;
}

}  // namespace cheddar::gpu
