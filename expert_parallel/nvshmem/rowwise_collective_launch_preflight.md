# Rowwise NVSHMEM Collective Launch Preflight

Date: 2026-06-26

## Status

Fix note.

## Summary

After upgrading the image for DeepEP V2 requirements, OLMo rowwise NVSHMEM runs
started failing with:

```text
/dvs/p4/build/sw/rel/gpgpu/toolkit/r13.2/main_nvshmem/src/device/launch/collective_launch.cpp:126:
error status: 1 (NVSHMEMX_ERROR_INVALID_VALUE) One or more PEs cannot launch
```

The failing command was the OLMo rowwise NVSHMEM path, not DeepEP V2 itself.
The wrapper script selected:

```text
ROWWISE_BACKEND=nvshmem
rowwise_nblocks=256
```

On the new NVSHMEM stack, `256` CTAs is too large for at least one rowwise
collective-launch kernel on 8x B300. The decisive preflight failure was:

```text
dispatchRowsPutWeighted<Half>:
requested rowwise_nblocks=256 exceeds max_grid=148 for block=(512,1,1)
```

The practical fix is:

```text
Use rowwise_nblocks=128 by default for intra-node OLMoE3 testruns.
Fail early during setup if an explicit value is too large.
Do not query or clamp inside the runtime launch hot path.
```

## Root Cause

OLMo rowwise NVSHMEM launches GPU-side collective kernels through
`nvshmemx_collective_launch`. The code historically assumed a fixed
`rowwise_nblocks=256` was safe for intra-node runs.

NVSHMEM 3.7/CUDA 13 on the new image is stricter, or at least exposes the
invalid launch more reliably. The older stack did not make this obvious, but
the hard-coded grid was still an unsafe assumption.

The failure is kernel-shape dependent. In the observed setup:

```text
kernel: dispatchRowsPutWeighted<Half>
threads/block: 512
requested grid: 256 blocks
NVSHMEM query max grid: 148 blocks
```

## Design Decision

Do not silently clamp.

Silent clamping hides a performance-relevant configuration error and makes
benchmarks hard to interpret. It also puts an NVSHMEM query in the runtime path
unless carefully cached.

The chosen behavior is strict setup preflight:

1. During setup, query `nvshmemx_collective_launch_query_gridsize` for the
   representative rowwise collective-launch kernels.
2. If `rowwise_nblocks` exceeds any queried max, raise a clear error before the
   first rowwise dispatch/combine.
3. During runtime, call `nvshmemx_collective_launch` directly with the requested
   grid and check the return status.

This gives no query/clamp overhead in the hot path while still failing before
compiled training enters the rowwise communication kernels.

## Implementation

Code paths updated:

```text
OLMo-core/src/olmo_core/kernels/cuda/symm_mem_vdev2d_kernel.cu
OLMo-core/src/olmo_core/kernels/cuda/symm_mem_vdev2d.cpp
OLMo-core/src/olmo_core/kernels/symm_mem_vdev2d.py
OLMo-core/src/olmo_core/nn/ddp/block.py
OLMo-core/src/olmo_core/nn/ddp/model.py
OLMo-core/src/scripts/train/OLMoE3-dev-260623-testrun.py
```

Important details:

- `checked_collective_launch(...)` no longer queries or clamps. It only checks
  `requested_blocks > 0`, launches, and reports launch status.
- `preflight_rowwise_collective_launches(nblocks)` is a Python-exposed wrapper
  around the C++/CUDA preflight.
- The Python wrapper caches by `(cuda_device, nblocks)` so repeated blocks do
  not redo the setup query.
- `OLMoDDPTransformerBlock.apply_ep(...)` calls preflight for
  `rowwise_transport == "nvshmem"` after the EP symmetric-memory group is
  registered and rowwise options are resolved.
- `OLMoDDPModel.prewarm_ep_no_sync_symm_buffers(...)` also calls the same
  cached preflight as a second setup guard.
- `OLMoE3-dev-260623-testrun.py` now defaults intra-node rowwise nblocks to
  `128`, with override:

```bash
export OLMOE3_TESTRUN_ROWWISE_NBLOCKS=128
```

The preflight cannot safely run before NVSHMEM initialization on this stack; a
standalone call before OLMo symmetric-memory init segfaulted. Keep the setup
call after group registration.

## Validation

Environment matched the DeepEP V2 image requirements:

```text
torch: 2.12.0+cu130
nvidia-nvshmem-cu13: 3.7.0
nvidia-nccl-cu13: 2.30.7
GPU: 8x NVIDIA B300 SXM6
```

Extension rebuild:

```bash
PYTHONPATH=/workspace/OLMo-core/src \
TORCH_CUDA_ARCH_LIST=10.3 \
python -m olmo_core.kernels.build_symm_mem_vdev2d_ext --inplace --backend cmake --force
```

Direct smoke:

```text
nblocks=256: fails in preflight before dispatch
nblocks=128: dispatch_ok=True, combine_ok=True on all 8 ranks
```

Model-facing benchmark:

```text
wave_ep_moe_bench.py --modes rowwise --rowwise-nblocks 128
```

The benchmark reached the BENCH line and completed forward/backward rowwise
work without the collective-launch invalid-value error.

The benchmark still hit the known NVSHMEM teardown segfault after printing the
result. Treat that as a separate cleanup/exit issue, not this launch-grid bug.

## Operational Rule

For rowwise NVSHMEM after the NVSHMEM 3.7 upgrade:

```text
rowwise_nblocks=128 is the current safe intra-node default.
rowwise_nblocks=256 is invalid on 8x B300 for weighted rowwise dispatch.
If tuning upward, rely on preflight to fail early and record the queried max.
```

Do not use runtime clamps for performance experiments. If a value is too large,
fail during setup and pick an explicit lower value.
