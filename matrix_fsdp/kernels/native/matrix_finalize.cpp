// Device-agnostic (CPU + CUDA) C++ orchestration helpers for the MatrixFSDP
// backward-finalize hot path. These sink the per-parameter Python loops that
// reset param.data to the local-shard views (and optionally clear grads) into
// a single compiled call, removing per-unit interpreter overhead from the hook
// path. No autograd graph construction, no collectives, no storage
// reallocation happens here — the storage resize, grad-bucket reduce, and
// scheduler policy stay in Python. The Python fallback in flat_buffer.py is the
// source of truth; a differential test pins the two paths to identical state.
#include <torch/extension.h>

#include <vector>

// Reset each parameter's .data to its precomputed local-shard view, matching
// `param.data = view` in Python. set_data swaps the underlying tensor without
// touching the autograd graph (same semantics as the Python attribute set).
// When clear_grad is true, also set param.grad to undefined (param.grad = None).
void reset_local_param_views(
    std::vector<at::Tensor> params,
    std::vector<at::Tensor> views,
    bool clear_grad) {
  TORCH_CHECK(
      params.size() == views.size(),
      "reset_local_param_views: params and views must have equal length, got ",
      params.size(), " vs ", views.size());
  const size_t n = params.size();
  for (size_t i = 0; i < n; ++i) {
    params[i].set_data(views[i]);
    if (clear_grad) {
      params[i].mutable_grad() = at::Tensor();
    }
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "reset_local_param_views",
      &reset_local_param_views,
      "Batch-reset parameter .data to local-shard views (optionally clearing .grad)");
}
