# Core C++ Extension (native finalize)

Optional, device-agnostic C++ extension (`matrix_fsdp._matrix_fsdp_core`) that
sinks per-unit backward-finalize Python loops into compiled code. It is built
from `matrix_fsdp/kernels/native/matrix_finalize.cpp` via a `CppExtension`
(no nvcc needed) and is **off by default** with a pure-Python fallback that is
the source of truth.

> **Measured benefit is currently negligible.** The first sunk function
> (`reset_local_param_views`, the `use_local_shards` per-parameter
> `param.data = view` + grad-clear loop) saves ~0.8µs/call (~25µs/step on a
> 16-unit model) — far below GPU step time. Per-unit Python operations are
> microsecond-scale, so sinking individual loops does not close the
> few-percent fwd/bwd gap vs FSDP2. This extension exists as **infrastructure +
> a worked example** for future sinks, not as a shipped speedup. See "When it
> actually helps" below before investing.

## Build

CPU-only, no CUDA toolkit required:

```bash
MATRIX_FSDP_BUILD_CORE_EXT=1 python setup.py build_ext --inplace
```

It is also built automatically whenever the CUDA kernels are built
(`MATRIX_FSDP_BUILD_CUDA_KERNELS=1` implies the core extension). A plain
`pip install` stays pure-Python (no compiler needed) — the extension is only
built when one of those flags is set, and code falls back to Python when it is
absent.

Verify it loaded:

```python
from matrix_fsdp.kernels.native_finalize import core_ext_status
print(core_ext_status())  # CoreExtStatus(available=True, ...)
```

## Enable at runtime

Two independent gates — both must hold for the C++ path to run:

| Env flag | Default | Effect |
| --- | --- | --- |
| `MATRIX_FSDP_BUILD_CORE_EXT=1` | off | build-time: compile the extension |
| `MATRIX_FSDP_ENABLE_NATIVE_FINALIZE=1` | off | run-time: use the C++ path (else Python fallback) |
| `MATRIX_FSDP_DISABLE_NATIVE_KERNELS=1` | off | kill switch: force the Python fallback even if built/enabled |

```bash
MATRIX_FSDP_ENABLE_NATIVE_FINALIZE=1 python train.py
```

When the extension is not built or the use-gate is off, the runtime uses the
Python loop in `flat_buffer.use_local_shards` — behavior is identical (a
differential test pins the two paths bit-for-bit).

## What it does today

`reset_local_param_views(params, views, clear_grad)` batches the per-parameter
`param.data = local_shard_view` (and optional `param.grad = None`) loop into one
compiled call via `set_data` / `mutable_grad`. It performs **no** collective,
**no** autograd graph construction, and **no** storage reallocation — the grad
reduce, storage shrink, scheduler policy, and lifecycle decisions stay in
Python. `flat_buffer` builds the param/view lists once per unit and reuses them.

## When it actually helps (and when it does not)

The benefit only appears on **host-bound** workloads — where per-unit Python
orchestration sits on the critical path and is not hidden behind GPU work
(small per-unit compute, many units, slow interconnect / PCIe). On
GPU-bound configs (large hidden, fast NVLink/H-series) the host overhead is
overlapped and there is little to no gap to close; benchmarks there show
MatrixFSDP fwd/bwd already at or ahead of FSDP2.

Even on host-bound configs, sinking an individual cheap loop (microseconds)
saves microseconds. Meaningful host-side wins came instead from removing
per-step **structural recomputes** in Python (e.g. lazy `mesh_metadata`), not
from C++-ifying small loops.

## Extending it (adding a new sink)

Each new sunk function must keep the dual-path contract:

1. **Add the C++ function** in `native/matrix_finalize.cpp` and bind it in the
   `PYBIND11_MODULE`. Keep it mechanical: tensor `set_data`/copy/view only.
   Do **not** issue collectives, register autograd hooks, or reallocate storage
   (no pointer changes — backward storage revival depends on storage identity;
   see the "full-param storage identity" invariant in `runtime_design.md`).
   The single source of truth for layout stays in Python; C++ receives
   pre-computed tensors/metadata and only executes.
2. **Add a Python wrapper** in `kernels/native_finalize.py` that returns `False`
   when unavailable/disabled so the caller runs the Python fallback.
3. **Keep the Python fallback** in place permanently (CPU users, unbuilt
   installs, and the kill switch all depend on it).
4. **Add a differential test** (see
   `test_flat_buffer.py::test_native_finalize_reset_local_views_matches_python_path`):
   run the same input through the Python and C++ paths and assert bit-identical
   state (aliasing, shape, grad, values). It skips when the extension is not
   built. This is the only guard against the two paths drifting and must be a
   CI gate. The extension is CPU-buildable specifically so this runs in the CPU
   gloo CI.
5. **Measure host-side, not end-to-end**, to judge value: time the sunk section
   directly with `perf_counter` (immune to GPU clock drift) rather than
   end-to-end step time on a shared/boosting GPU, where thermal/clock noise
   (10%+ run-to-run on consumer cards without locked clocks) swamps a
   sub-millisecond change.
