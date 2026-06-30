# Inter-Node NVSHMEM Device-Side GET Hang

Date: 2026-06-24

## Executive Summary

We are investigating a CUDA hang in a GPU kernel that uses device-side NVSHMEM
GET to copy rows from a symmetric buffer on another GPU. The original symptom
appeared inside an expert-parallel neural-network communication path, but the
failure has been reduced to a standalone NVSHMEM smoke test that does not create
the model, does not run GEMMs, and does not depend on application-level routing.

The isolated finding is:

```text
A CUDA kernel that calls nvshmemx_getmem_warp to GET BF16 rows from a peer GPU
on another node launches successfully, returns control to Python, and then never
completes by the following torch.cuda.synchronize().
```

The same code path passes for:

- same-PE reads,
- single-node all-to-all reads,
- 2-node jobs where each rank only GETs from ranks on its local node.
- 2-node remote-node GET when the local GET destination is also symmetric
  memory.

It fails when the peer ranks are on the other node and the local GET destination
is ordinary PyTorch CUDA memory. This strongly suggests the issue is an IBGDA
memory-visibility requirement for the local destination of remote-node GET, not
the row-routing logic or the neural-network application.

## What the Test Does, Without Application Jargon

There are 16 GPU processes, called PEs in NVSHMEM terms:

```text
node 0: ranks / PEs 0..7
node 1: ranks / PEs 8..15
```

Every PE allocates the same-shaped symmetric GPU tensor:

```text
expert_out[expert_rows, dim]  # BF16
```

The name `expert_out` is historical from the application. In the standalone
test it is simply "the symmetric source buffer to read from." Likewise,
`expert_rows` just means the number of rows in that source buffer.

Each PE fills its local `expert_out` with a constant value equal to:

```text
rank + 1
```

Then each PE launches a CUDA kernel. The kernel is given two integer tensors:

```text
src_ranks[rows, top_k]  # which remote PE to read from
src_rows[rows, top_k]   # which row index to read from on that PE
```

For every requested route `(row, k)`, the CUDA kernel performs the equivalent
of:

```text
out[row, k, :] = GET expert_out[src_rows[row, k], :] from PE src_ranks[row, k]
```

Here `top_k` is just the number of row reads requested for each local output row.
It does not require knowing anything about the neural-network routing policy.

The device primitive used by the kernel is:

```text
nvshmemx_getmem_warp
```

After the kernel launch returns, the Python test calls:

```python
torch.cuda.synchronize()
```

If the GETs complete, the test checks that the output contains the rank-coded
values expected from `src_ranks`. If the GETs do not complete, the synchronize
call hangs until an outer timeout interrupts the job.

The failing case does not require any neural-network computation. It only
requires a CUDA kernel doing device-side NVSHMEM GETs from peer GPUs on the
other node.

## Glossary

PE:
An NVSHMEM processing element. In this test, one OS process controls one GPU, so
PE, distributed rank, and GPU process are effectively the same thing.

Symmetric tensor / symmetric buffer:
A GPU allocation that exists with the same size on every PE and can be accessed
by other PEs through NVSHMEM using a local symmetric address plus a destination
PE.

GET:
A one-sided read. The local GPU kernel pulls data from a symmetric allocation on
another PE.

PUT:
A one-sided write. The local GPU kernel pushes data into a symmetric allocation
on another PE.

Local-node peer:
Another PE whose GPU is on the same machine.

Remote-node peer:
A PE whose GPU is on the other machine, reached over the inter-node fabric.

`gather_get` in this report:
The minimal test wrapper around the CUDA kernel that performs row-wise
`nvshmemx_getmem_warp` operations and writes the fetched rows into a local
output tensor.

`combine_get` in this report:
The application-facing wrapper that first does the same row-wise GET into a
temporary local tensor, then launches a local CUDA reduction. In the failing
remote-node case it hangs before that reduction can complete, because the GET
kernel does not complete.

## Environment

Cluster setup:

```text
nodes: 2
GPUs per node: 8
total ranks / PEs: 16
hostfile: /workspace/hostfile2
node0: holmes-cs-aus-521
node1/current: holmes-cs-aus-533
shared filesystem: /workspace
```

Runtime details observed in logs:

```text
PyTorch: 2.12.0+cu130
NCCL: 2.29.7+cuda13.2
```

Relevant inter-node environment:

```bash
export OLMO_USE_OWN_SYMM_MEM=1
export NVSHMEM_IB_ENABLE_IBGDA=1
export NVSHMEM_IBGDA_NIC_HANDLER=cpu_host_memory
export NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=ib
export NCCL_SOCKET_IFNAME=ib
export NCCL_IB_DISABLE=0
```

We also tried:

```bash
export NVSHMEM_DISABLE_CUDA_VMM=1
```

That did not fix the isolated remote-node GET hang.

## Original Symptom

This section gives application context only. The standalone smoke test above is
the important reproducer for an NVSHMEM expert.

Our application is a distributed Mixture-of-Experts style neural network. Each
GPU owns some input rows and some "expert" computation. A communication step
sends rows to the GPUs that own the selected experts, then later retrieves the
expert outputs back to the original owning GPU.

The original failure was in the "retrieve expert outputs" stage for regular
BF16 rowwise expert parallelism, with EP=16 and 128 total experts across two
nodes. The default regular rowwise forward path uses PUT for the first exchange
and GET for the retrieval stage:

```text
first exchange:
  rowwise_dispatch_put
  -> dispatchRowsPut
  -> nvshmemx_putmem_warp

retrieve outputs:
  rowwise_combine_get
  -> gatherRowsGet
  -> nvshmemx_getmem_warp
  -> combineRowsReduceKernel
```

With debug prints around the Python rowwise path, all ranks reached:

```text
rowwise:dispatch-exit
rowwise:experts-exit
rowwise:combine-exit
rowwise:exit
```

The benchmark then failed to reach its result print before a timeout. The next
benchmark step is CUDA/event synchronization, so the queued CUDA work after the
combine path was not completing.

An alternate implementation on the same two nodes completed. That alternate path
uses a PUT-style retrieval protocol into route windows followed by a local
reduce, which avoids the regular GET retrieval path.

## Important A/B Result

We added a forward-only regular rowwise ablation:

```bash
export OLMO_MOE_ROWWISE_COMBINE_PUT=1
```

This changes the regular BF16 retrieval stage from a GET-based protocol to a
PUT-based protocol. With this switch:

- the local correctness test passed,
- the small two-node EP=16 forward benchmark completed,
- the large two-node EP=16 forward benchmark completed.

Large completed shape:

```text
tokens/rank=16384
d_model=6144
hidden=6144
num_experts=128
top_k=8
rowwise_nblocks=32
host_ms/iter(max_rank)=55.012
```

The identical regular rowwise command without this PUT-combine switch wedges.

This narrowed the application-level failure to the default GET retrieval path.

## Standalone Reproducer

We added a standalone smoke test:

```text
/workspace/OLMo-core/src/scripts/train/debug/rowwise_nvshmem_get_smoke.py
```

It bypasses the neural-network component entirely. It only does:

1. initialize `torch.distributed`,
2. allocate a symmetric BF16 `expert_out`,
3. fill `expert_out` with a rank-coded value,
4. build synthetic `src_ranks/src_rows`,
5. call the low-level rowwise wrappers directly:

```text
rowwise_gather_get
rowwise_combine_get
rowwise_combine_get_fused
```

The two-node launcher is:

```text
/workspace/tasks/june24/scratch/run_rowwise_nvshmem_get_smoke_node.sh
```

The useful peer patterns are:

```text
self         # each rank GETs from itself
local_node   # 2-node job, each rank only GETs from ranks on same node
remote_node  # 2-node job, each rank only GETs from corresponding ranks on other node
all_to_all   # route ids distributed over all ranks
```

## Minimal Failing Shape

The remote-node hang reproduces with a tiny transfer:

```text
rows=16
expert_rows=32
dim=128
top_k=8
nblocks=4
warmup=1
iters=1
dtype=BF16
```

In this shape, each PE attempts only `rows * top_k = 128` row reads, where each
row is `dim * sizeof(BF16) = 256` bytes. That is only 32 KiB of requested payload
per PE before considering protocol overhead.

This is intentionally much smaller than the original neural-network benchmark,
so the issue is not large payload size or GEMM pressure.

## Reproduction Commands

Two-node local-node GET, expected to pass:

```bash
timeout -s INT 130 bash /workspace/beaker-toolbox/run_script_remotely.sh \
  /workspace/hostfile2 \
  /workspace/tasks/june24/scratch/run_rowwise_nvshmem_get_smoke_node.sh \
  "--mode gather_get --rows 16 --expert-rows 32 --dim 128 --top-k 8 \
   --nblocks 4 --warmup 1 --iters 1 --peer-pattern local_node"
```

Two-node remote-node GET, expected to hang:

```bash
timeout -s INT 130 bash /workspace/beaker-toolbox/run_script_remotely.sh \
  /workspace/hostfile2 \
  /workspace/tasks/june24/scratch/run_rowwise_nvshmem_get_smoke_node.sh \
  "--mode gather_get --rows 16 --expert-rows 32 --dim 128 --top-k 8 \
   --nblocks 4 --warmup 1 --iters 1 --peer-pattern remote_node --debug"
```

Two-node remote-node `rowwise_combine_get`, expected to hang:

```bash
timeout -s INT 130 bash /workspace/beaker-toolbox/run_script_remotely.sh \
  /workspace/hostfile2 \
  /workspace/tasks/june24/scratch/run_rowwise_nvshmem_get_smoke_node.sh \
  "--mode combine_get --rows 16 --expert-rows 32 --dim 128 --top-k 8 \
   --nblocks 4 --warmup 1 --iters 1 --peer-pattern remote_node --debug"
```

## Smoke Test Matrix

| Mode | Peer pattern | Result |
| --- | --- | --- |
| `gather_get` | `self` in 2-node / 16-rank job | pass, `host_ms/iter(max_rank)=0.393`, `max_err=0` |
| `gather_get` | single-node 8-GPU `all_to_all` | pass, `host_ms/iter(max_rank)=0.369`, `max_err=0` |
| `gather_get` | 2-node `local_node` | pass, `host_ms/iter(max_rank)=0.324`, `max_err=0` |
| `gather_get` | 2-node `remote_node` | timeout at CUDA sync after GET launch |
| `gather_get` | 2-node `remote_node`, `NVSHMEM_DISABLE_CUDA_VMM=1` | timeout at CUDA sync after GET launch |
| `gather_get` | 2-node `remote_node`, `--symmetric-output` | pass, `host_ms/iter(max_rank)=0.837`, `max_err=0` |
| `combine_get` | 2-node `local_node` | pass, `host_ms/iter(max_rank)=0.319`, `max_err=0` |
| `combine_get` | 2-node `remote_node` | timeout at CUDA sync after GET launch |

## Where It Hangs

With `--debug`, all ranks print messages like:

```text
after expert_out rendezvous
after expert_out fill
after route tensors
after probs
warmup 0 begin
before rowwise_gather_get
after rowwise_gather_get launch
warmup 0 launched
before post-warmup cuda synchronize
```

Then the job times out. The timeout interrupts ranks in:

```text
torch.cuda.synchronize()
```

For `combine_get`, the analogous trace is:

```text
before combine_get
after combine_get launch
before post-warmup cuda synchronize
```

and then timeout.

The extension call returns to Python, so the kernel launch itself is not
blocking. The pending CUDA work from the device-side GET kernel does not
complete.

## GET Source and Destination Memory

In the failing default tests, the GET source is symmetric memory, but the GET
destination is ordinary local CUDA memory.

Source:

```python
expert_out = olmo_symm_mem.empty(...)
olmo_symm_mem.rendezvous(expert_out, group=group)
```

This means `expert_out` is an NVSHMEM symmetric allocation. It exists on every
PE with the same shape and is the remote source read by `nvshmemx_getmem_warp`.

Destination in direct `gather_get` mode:

```python
out = torch.empty(out_shape, device=device, dtype=dtype)
```

unless the optional smoke-test flag `--symmetric-output` is passed.

Destination in `combine_get` mode:

```cpp
// Local temporary gather buffer [N, K, D] before reduction to [N, D].
gathered = at::empty({num_out_rows, top_k, dim}, out.options());
```

unless an optional `gathered_out` tensor is explicitly provided. In the failing
default tests, no `gathered_out` is provided, so the destination pointer passed
to `nvshmemx_getmem_warp` is backed by a normal PyTorch CUDA allocation, not by
`olmo_symm_mem.empty` and not by an explicit NVSHMEM registration call.

The actual GET call is:

```cpp
nvshmemx_getmem_warp(
    dst_ptr,  // ordinary local CUDA memory in the failing default tests
    (const char*)expert_out_data + static_cast<size_t>(src_row) * row_bytes,
    row_bytes,
    peer_global);
```

The smoke test has a `--symmetric-output` option that makes the destination
symmetric as an ablation. That ablation passed:

```text
mode=gather_get
peer_pattern=remote_node
symmetric_output=True
host_ms/iter(max_rank)=0.837
max_err=0.000000
```

This matches a previous independent finding for inter-node IBGDA PUT: the API
level may not generally require the local side of an RMA operation to be
symmetric, but this GPU-initiated inter-node IBGDA path appears to require the
local memory touched by the NIC/GPU transport to be NVSHMEM-visible. For PUT the
sensitive local pointer is the source; for GET the sensitive local pointer is
the destination.

## Interpretation

The smallest conclusion we can defend from the data:

```text
Our device-side nvshmemx_getmem_warp row-copy kernel completes for same-node
peers, and completes for remote-node peers when the local destination is
symmetric/NVSHMEM-visible. It does not complete for remote-node peers when the
local destination is an ordinary PyTorch CUDA allocation.
```

Things this appears to rule out:

- Neural-network router logic.
- Expert compute / grouped matrix multiplication.
- Large shape pressure.
- Python autograd orchestration.
- Remote source symmetric allocation in general, because the source is symmetric
  in both passing and failing runs.
- Local/NVLink GET, because single-node all-to-all and 2-node local-node passes.
- CUDA VMM as the only issue, because `NVSHMEM_DISABLE_CUDA_VMM=1` did not fix
  the remote-node repro.

Things still open:

- Whether this local-destination visibility requirement is expected for
  GPU-initiated inter-node IBGDA GET.
- Whether a normal PyTorch CUDA allocation could be explicitly registered and
  used as a GET destination, or whether it must be allocated from NVSHMEM
  symmetric memory.
- Whether our production GET path should require/stage into symmetric gather
  scratch for inter-node EP.
- Whether IBGDA actually initializes on the intended path or falls back in a way
  that affects device-side GET progress.
- Whether this environment requires an additional NVSHMEM launch/progress mode,
  transport variable, or registered-buffer mode.

## Source Code Pointers

Python smoke:

```text
/workspace/OLMo-core/src/scripts/train/debug/rowwise_nvshmem_get_smoke.py
```

Launcher:

```text
/workspace/tasks/june24/scratch/run_rowwise_nvshmem_get_smoke_node.sh
```

Python wrapper:

```text
/workspace/OLMo-core/src/olmo_core/kernels/symm_mem_vdev2d.py
```

C++ binding:

```text
/workspace/OLMo-core/src/olmo_core/kernels/cuda/symm_mem_vdev2d.cpp
```

CUDA kernels:

```text
/workspace/OLMo-core/src/olmo_core/kernels/cuda/symm_mem_vdev2d_kernel.cu
```

The relevant CUDA path is `gatherRowsGet`, which uses:

```text
nvshmemx_getmem_warp
```

The original application path that exposed this failure is:

```text
_RowwiseCombineWeightedAutograd.forward
  -> rowwise_combine_get
     -> gatherRowsGet
     -> combineRowsReduceKernel
```

## Related Code and Kernels

This section includes the relevant reduced code snippets so the report can be
read without opening the repository. These snippets omit shape checks and some
error handling, but keep the actual call chain and NVSHMEM primitives.

### Python Entry Points

File:

```text
/workspace/OLMo-core/src/olmo_core/kernels/symm_mem_vdev2d.py
```

Minimal direct GET wrapper used by the standalone `gather_get` smoke:

```python
@torch.compiler.disable
def rowwise_gather_get(
    expert_out: torch.Tensor,  # symmetric source buffer [C, D]
    out: torch.Tensor,         # local destination buffer [R, D]
    src_ranks: torch.Tensor,   # int64 [R, 1]
    src_rows: torch.Tensor,    # int64 [R, 1]
    group_name: str,
    *,
    nblocks: int = 0,
    pre_barrier: bool = True,
    post_barrier: bool = False,
) -> None:
    ext = _load_cuda_extension()
    ext.rowwise_gather_get(
        expert_out,
        out,
        src_ranks,
        src_rows,
        group_name,
        nblocks,
        pre_barrier,
        post_barrier,
    )
```

Application-facing GET plus local reduce wrapper used by `combine_get`:

```python
@torch.compiler.disable
def rowwise_combine_get(
    expert_out: torch.Tensor,  # symmetric source buffer [C, D]
    out: torch.Tensor,         # local reduced output [N, D]
    src_ranks: torch.Tensor,   # int64 [N, K]
    src_rows: torch.Tensor,    # int64 [N, K]
    group_name: str,
    *,
    probs: Optional[torch.Tensor] = None,       # optional float32 [N, K]
    nblocks: int = 0,
    gathered_out: Optional[torch.Tensor] = None,
    pre_barrier: bool = True,
    post_barrier: bool = False,
) -> None:
    ext = _load_cuda_extension()
    ext.rowwise_combine_get(
        expert_out,
        out,
        src_ranks,
        src_rows,
        probs,
        group_name,
        nblocks,
        gathered_out,
        pre_barrier,
        post_barrier,
    )
```

### Pybind C++ Bindings

File:

```text
/workspace/OLMo-core/src/olmo_core/kernels/cuda/symm_mem_vdev2d.cpp
```

The relevant exposed functions and defaults are:

```cpp
m.def(
    "rowwise_combine_get",
    &rowwise_combine_get,
    "NVSHMEM row-wise combine: get remote rows and merge to token outputs",
    py::arg("expert_out"),
    py::arg("out"),
    py::arg("src_ranks"),
    py::arg("src_rows"),
    py::arg("probs") = std::nullopt,
    py::arg("group_name"),
    py::arg("nblocks") = 0,
    py::arg("gathered_out") = std::nullopt,
    py::arg("pre_barrier") = true,
    py::arg("post_barrier") = false);

m.def(
    "rowwise_gather_get",
    &rowwise_gather_get,
    "NVSHMEM row-wise gather: one-to-one get remote rows to local rows",
    py::arg("expert_out"),
    py::arg("out"),
    py::arg("src_ranks"),
    py::arg("src_rows"),
    py::arg("group_name"),
    py::arg("nblocks") = 0,
    py::arg("pre_barrier") = true,
    py::arg("post_barrier") = false);
```

### CUDA GET Kernel

File:

```text
/workspace/OLMo-core/src/olmo_core/kernels/cuda/symm_mem_vdev2d_kernel.cu
```

This is the core row-copy kernel used by both `rowwise_gather_get` and
`rowwise_combine_get`. One warp handles one route at a time. Each route says:
read one row from `expert_out_data` on PE `src_ranks[route_id]`, row
`src_rows[route_id]`, into the local contiguous route slot.

```cpp
template <bool ZERO_INVALID_ROWS>
__global__ void gatherRowsGet(
    const void* expert_out_data,
    void* gathered_data,
    const int64_t* src_ranks,
    const int64_t* src_rows,
    size_t row_bytes,
    int64_t num_out_rows,
    int64_t top_k,
    int64_t expert_capacity_rows,
    nvshmem_team_t team,
    const int* rank_to_pe,
    int group_size) {
  CUDA_KERNEL_ASSERT(team != NVSHMEM_TEAM_INVALID);

  int npes = olmo_route_npes(team, rank_to_pe, group_size);
  int64_t num_routes = num_out_rows * top_k;
  int warp_id = threadIdx.x / WARP_SIZE;
  int lane_id = threadIdx.x % WARP_SIZE;

  int64_t route_id =
      static_cast<int64_t>(blockIdx.x) * ROWWISE_WARPS_PER_BLOCK + warp_id;
  int64_t route_stride =
      static_cast<int64_t>(gridDim.x) * ROWWISE_WARPS_PER_BLOCK;

  for (; route_id < num_routes; route_id += route_stride) {
    int64_t peer = src_ranks[route_id];
    int64_t src_row = src_rows[route_id];
    char* dst_ptr =
        (char*)gathered_data + static_cast<size_t>(route_id) * row_bytes;

    if (peer < 0 || src_row < 0) {
      if constexpr (ZERO_INVALID_ROWS) {
        for (size_t i = static_cast<size_t>(lane_id); i < row_bytes; i += WARP_SIZE) {
          dst_ptr[i] = 0;
        }
      }
      continue;
    }

    CUDA_KERNEL_ASSERT(peer < npes);
    CUDA_KERNEL_ASSERT(src_row < expert_capacity_rows);

    auto peer_global =
        olmo_route_peer_global(team, rank_to_pe, static_cast<int>(peer));

    nvshmemx_getmem_warp(
        dst_ptr,
        (const char*)expert_out_data + static_cast<size_t>(src_row) * row_bytes,
        row_bytes,
        peer_global);
  }
}
```

The rank translation helper is:

```cpp
__device__ __forceinline__ int olmo_route_peer_global(
    nvshmem_team_t team,
    const int* rank_to_pe,
    int peer) {
  return rank_to_pe == nullptr
      ? nvshmem_team_translate_pe(team, peer, NVSHMEM_TEAM_WORLD)
      : rank_to_pe[peer];
}
```

In the current failing runs, `rank_to_pe` is the application group mapping for
the 16-rank world, so `peer_global` should be the global NVSHMEM PE corresponding
to the requested distributed rank.

### `rowwise_gather_get` C++ Launch Path

This is the direct smoke-test path. It launches `gatherRowsGet<false>` via
`nvshmemx_collective_launch`. The default is a pre-barrier and no post-barrier.

```cpp
void rowwise_gather_get(
    at::Tensor& expert_out,
    at::Tensor& out,
    at::Tensor& src_ranks,
    at::Tensor& src_rows,
    const std::string& group_name,
    int64_t nblocks,
    bool pre_barrier,
    bool post_barrier) {
  auto* olmo_group = olmo_symm_find_group(group_name);
  auto stream = at::cuda::getCurrentCUDAStream();
  nvshmem_team_t team = NVSHMEM_TEAM_WORLD;
  const int* rank_to_pe_dev = olmo_group->rank_to_pe_dev;
  int group_size = olmo_group->world_size;

  maybe_init_nvshmem_cumodule(
      reinterpret_cast<const void*>(gatherRowsGet<false>));

  int64_t num_out_rows = out.size(0);
  int64_t top_k = 1;
  int64_t expert_capacity_rows = expert_out.size(0);
  size_t row_bytes =
      static_cast<size_t>(expert_out.stride(0)) * expert_out.element_size();
  int num_blocks = resolve_num_blocks_rowwise(num_out_rows, nblocks, true);

  if (pre_barrier) {
    nvshmemx_barrier_on_stream(team, stream.stream());
  }

  const void* expert_out_ptr = expert_out.data_ptr();
  void* out_ptr = out.mutable_data_ptr();
  const int64_t* src_ranks_ptr =
      reinterpret_cast<const int64_t*>(src_ranks.data_ptr());
  const int64_t* src_rows_ptr =
      reinterpret_cast<const int64_t*>(src_rows.data_ptr());

  void* args[] = {
      &expert_out_ptr,
      &out_ptr,
      &src_ranks_ptr,
      &src_rows_ptr,
      &row_bytes,
      &num_out_rows,
      &top_k,
      &expert_capacity_rows,
      &team,
      &rank_to_pe_dev,
      &group_size};

  nvshmemx_collective_launch(
      (const void*)gatherRowsGet<false>,
      dim3(num_blocks),
      dim3(ROWWISE_THREADS_PER_BLOCK),
      args,
      0,
      stream);

  if (post_barrier) {
    nvshmemx_barrier_on_stream(team, stream.stream());
  }
}
```

The hang is observed after this launch returns, at the next
`torch.cuda.synchronize()`, for remote-node peers.

### `rowwise_combine_get` C++ Launch Path

This path is the application-facing version. It launches the same GET kernel
into a temporary gathered buffer shaped `[N, K, D]`, then launches a local CUDA
reduction into `[N, D]`.

```cpp
void rowwise_combine_get(...) {
  auto* olmo_group = olmo_symm_find_group(group_name);
  auto stream = at::cuda::getCurrentCUDAStream();
  nvshmem_team_t team = NVSHMEM_TEAM_WORLD;
  const int* rank_to_pe_dev = olmo_group->rank_to_pe_dev;
  int group_size = olmo_group->world_size;

  maybe_init_nvshmem_cumodule(
      reinterpret_cast<const void*>(gatherRowsGet<true>));

  int64_t num_out_rows = out.size(0);
  int64_t top_k = src_ranks.size(1);
  int64_t dim = out.size(1);
  int64_t expert_capacity_rows = expert_out.size(0);
  size_t row_bytes =
      static_cast<size_t>(expert_out.stride(0)) * expert_out.element_size();
  int num_blocks =
      resolve_num_blocks_rowwise(num_out_rows * top_k, nblocks, true);

  if (pre_barrier) {
    nvshmemx_barrier_on_stream(team, stream.stream());
  }

  at::Tensor gathered =
      gathered_out.has_value()
          ? *gathered_out
          : at::empty({num_out_rows, top_k, dim}, out.options());

  void* args[] = {
      &expert_out_ptr,
      &gathered_ptr,
      &src_ranks_ptr,
      &src_rows_ptr,
      &row_bytes,
      &num_out_rows,
      &top_k,
      &expert_capacity_rows,
      &team,
      &rank_to_pe_dev,
      &group_size};

  nvshmemx_collective_launch(
      (const void*)gatherRowsGet<true>,
      dim3(num_blocks),
      dim3(ROWWISE_THREADS_PER_BLOCK),
      args,
      0,
      stream);

  combineRowsReduceKernel<<<grid, block, 0, stream>>>(...);
}
```

Because the direct `rowwise_gather_get` smoke hangs before any local reduction
is involved, the reduction kernel is not required to reproduce the problem.

## Relevant Documentation / Notes

NVSHMEM symmetric memory model:

```text
https://docs.nvidia.com/nvshmem/api/using.html
```

The docs describe symmetric memory as a collectively allocated GPU-memory heap
accessible by `<symmetric_address, destination_PE>`, with address translation
performed by the NVSHMEM runtime.

NVSHMEM collective participation:

```text
https://docs.nvidia.com/nvshmem/api/gen/api/collectives.html
```

Collectives over a team must be entered by the relevant PEs consistently. Our
smoke test passes same-node collectives/rendezvous and only fails after
cross-node GET launch.

NVSHMEM memory ordering/completion:

```text
https://docs.nvidia.com/nvshmem/api/gen/api/ordering.html
```

This is relevant because the failure is observed as pending CUDA work not
completing after a device-side RMA GET.

NVSHMEM TMA policy:

```text
https://docs.nvidia.com/nvshmem/api/tma.html
```

TMA does not add separate put/get APIs; NVSHMEM routes existing put/get calls
through TMA only when policy, topology, architecture, and transfer shape permit.
This likely does not explain a remote-node IB failure directly, but it matters
for intra-node behavior and perf interpretation.

CUDA VMM workaround note:

```text
https://forums.developer.nvidia.com/t/potential-nvshmem-allocated-memory-performance-issue/275416
```

There is a public NVIDIA forum note about disabling CUDA VMM for one NVSHMEM
symmetric-heap issue. We tested `NVSHMEM_DISABLE_CUDA_VMM=1`; it did not fix
this specific remote-node GET hang.

## Questions for an NVSHMEM / IBGDA Expert

1. For GPU-initiated inter-node IBGDA GET, is the local destination pointer
   required to be NVSHMEM-visible/registered even though it is local memory?
2. If yes, is symmetric allocation required, or should explicit buffer
   registration of a normal CUDA allocation also work?
3. Are there known differences in memory visibility requirements between
   device-side PUT source pointers and GET destination pointers over IBGDA?
4. Does `NVSHMEM_IBGDA_NIC_HANDLER=cpu_host_memory` affect device-side GET
   destination visibility/progress?
5. Are there required launch modes, cooperative launch constraints, proxy
   progress settings, QP settings, or transport environment variables for this
   use case?
6. Should we use a different primitive for remote-node GET, such as a QP API,
   block-scoped API, NBI+quiet pattern, or a PUT-based protocol?
7. Are there recommended NVSHMEM diagnostics to confirm whether IBGDA is active
   for device-side GET and whether it falls back to a CPU/proxy path?

## Current Workaround

For the original application, a PUT-based retrieval protocol works in the
two-node benchmark. Another implementation that also avoids remote-node GET
completes as well. The direct GET smoke also completes when its destination is
symmetric. Therefore, the practical options for inter-node expert parallelism
are:

- avoid device-side remote-node GET by using a PUT-based retrieval protocol, or
- keep GET but make the GET destination/gather scratch symmetric or otherwise
  NVSHMEM-visible.

## Follow-Up Performance Result

Date: 2026-06-25

After fixing the regular-rowwise wrapper to pass a symmetric `combine_gather`
scratch to the GET kernel whenever that scratch is available, the full
inter-node regular-rowwise forward path completes with GET.

Benchmark shape:

```text
regular rowwise forward only
tokens/rank = 16384
d_model = hidden = 6144
top_k = 8
capacity_factor = 1.25
rowwise_nblocks = 32
shared expert disabled
torch.compile disabled
host-synchronized timing enabled
```

NVLink / single node:

```text
ranks = 8
total experts = 64
GET, default local gather scratch:       37.965 ms
GET, symmetric local gather scratch:     38.106 ms
PUT combine ablation:                    30.381 ms
```

IB / two nodes:

```text
ranks = 16
total experts = 128
GET, symmetric local gather scratch:     44.412 ms
PUT combine ablation:                    54.803 ms
auto policy, env unset:                  44.447 ms
```

Interpretation:

- The symmetric gather scratch itself is not a meaningful regression on NVLink
  in this test: default GET and symmetric-scratch GET are within about 0.4%.
- On single-node NVLink, the PUT-combine ablation is faster for this
  forward-only shape.
- On two-node IB, fixed GET is substantially faster than the PUT-combine
  ablation for this forward-only shape.
- The PUT-combine ablation is currently a no-grad/forward-only regular-rowwise
  path, so these numbers should not be read as a full training backward
  comparison.

Current performance recommendation:

- Use GET combine with symmetric/NVSHMEM-visible gather scratch as the regular
  rowwise inter-node default.
- Keep PUT combine as an ablation/fallback and as the natural direction for
  wave/pipelined rowwise, but do not switch regular rowwise to PUT by default
  based on the current IB numbers.

Implementation note:

- `OLMO_MOE_ROWWISE_COMBINE_PUT=auto` is now the default regular-rowwise
  no-grad policy.
- Auto selects PUT when `ep_world_size` fits inside the local device set
  (single-node/NVLink), and GET when `ep_world_size` exceeds the local device
  set (inter-node/IB).
- Explicit `OLMO_MOE_ROWWISE_COMBINE_PUT=0` and `=1` still force GET and PUT
  respectively for ablations.
