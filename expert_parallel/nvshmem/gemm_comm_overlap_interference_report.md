# GEMM and NVSHMEM Rowwise Communication Overlap Interference

Date: 2026-06-25

## Summary

We are experimenting with a wave-style expert-parallel MoE path that tries to
pipeline:

```text
dispatch rows -> expert GEMMs -> combine rows
```

across multiple waves. The communication is implemented as GPU-launched
NVSHMEM row-wise PUT kernels. The compute is grouped GEMM plus SwiGLU plus
grouped GEMM.

The open question is whether GPU-side rowwise communication can overlap with
large GEMMs without slowing the GEMMs enough to erase the benefit.

The short finding from an isolated microbenchmark is:

```text
Even with nblocks=1, overlapping rowwise NVSHMEM PUT with the expert GEMM
workload slows the GEMM by about 23%.

Reducing nblocks makes the communication kernel run much longer, but it does
not make the GEMM meaningfully faster. The best net overlap in this test is
around nblocks=32-128, not small CTA counts.
```

This suggests the current overlap design is not a free win. The communication
kernels appear to consume shared GPU resources (SM scheduling, L2/memory
fabric, NVLink/IB path, or related runtime/barrier work) in a way that slows
the GEMMs even at low CTA counts.

## Context

The rowwise EP transport sends token rows between ranks. Each row is a full
BF16 feature vector. For the current large inter-node benchmark:

```text
nodes:                2
GPUs:                 16 total
EP size:              16
tokens/rank:          16,384
d_model:              6,144
hidden:               6,144
top_k:                8
num waves:            4
routes per wave/rank: 16,384 * 8 / 4 = 32,768
row bytes:            6,144 * 2 = 12 KiB
```

The communication path is `nvshmemx_putmem_warp` from GPU kernels. We ran with:

```bash
OLMO_USE_OWN_SYMM_MEM=1
NVSHMEM_IB_ENABLE_IBGDA=1
NVSHMEM_IBGDA_NIC_HANDLER=cpu_host_memory
NCCL_SOCKET_IFNAME=ib
NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=ib
```

## Current Wave Scheduling

The current rowwise-wave forward uses three streams: dispatch, compute, and
combine. Each wave dispatches rows, waits for that wave's dispatch event, runs
the expert compute, and then combines the result.

Relevant code:

```text
/workspace/OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise_wave.py
```

Key excerpt:

```python
with torch.cuda.stream(dispatch_stream):
    symm_mem_vdev2d_kernels.rowwise_dispatch_put_compact(
        dispatch_input_contig,
        dispatch_out,
        compact_route_records,
        compact_wave_offsets,
        wave_idx,
        group_name,
        nblocks=int(nblocks),
        pre_barrier=False,
        post_barrier=True,
    )
dispatch_done_events.append(record_stream_event_no_compile(dispatch_stream))

wait_event_no_compile(compute_stream, dispatch_done_events[wave_idx])
with torch.cuda.stream(compute_stream):
    grouped_mm_row_offset(...)
    h = swiglu_valid_prefix(...)
    grouped_mm_row_offset(...)

wait_event_no_compile(combine_stream, compute_done_events[wave_idx])
with torch.cuda.stream(combine_stream):
    symm_mem_vdev2d_kernels.rowwise_combine_put(
        combine_in,
        gathered_routes,
        inverse_route_meta,
        wave_row_start,
        wave_num_rows,
        group_name,
        nblocks=int(nblocks),
        pre_barrier=False,
        post_barrier=True,
    )
```

## Communication Kernels

The compact dispatch kernel maps compact route records to remote row PUTs.

Relevant code:

```text
/workspace/OLMo-core/src/olmo_core/kernels/cuda/symm_mem_vdev2d_kernel.cu
```

Dispatch excerpt:

```cpp
__global__ void dispatchRowsPutCompact(
    const void* input_data,
    void* out_data,
    const int64_t* route_records,
    const int64_t* wave_offsets,
    int64_t wave_idx,
    size_t row_bytes,
    int64_t num_input_rows,
    int64_t out_capacity_rows,
    nvshmem_team_t team,
    const int* rank_to_pe,
    int group_size) {
  int64_t route_start = wave_offsets[wave_idx];
  int64_t route_end = wave_offsets[wave_idx + 1];
  int64_t local_idx =
      static_cast<int64_t>(blockIdx.x) * ROWWISE_WARPS_PER_BLOCK + warp_id;
  int64_t stride =
      static_cast<int64_t>(gridDim.x) * ROWWISE_WARPS_PER_BLOCK;
  for (; route_start + local_idx < route_end; local_idx += stride) {
    const int64_t* record = route_records + (route_start + local_idx) * 4;
    int64_t src_row = record[0];
    int64_t dst_row = record[1];
    int64_t peer = record[2];
    int peer_global = olmo_route_peer_global(team, rank_to_pe, peer);
    nvshmemx_putmem_warp(
        (char*)out_data + static_cast<size_t>(dst_row) * row_bytes,
        (const char*)input_data + static_cast<size_t>(src_row) * row_bytes,
        row_bytes,
        peer_global);
  }
}
```

The combine PUT kernel has the same broad pattern: one warp handles a row and
uses `nvshmemx_putmem_warp` to send the row to the source rank's gathered route
slot.

## Microbenchmark Design

Script:

```text
/workspace/tasks/june24/scratch/comm_gemm_interference_bench.py
```

Launcher:

```text
/workspace/tasks/june24/scratch/run_inter_node_comm_gemm_interference_node.sh
```

The benchmark measures:

1. GEMM workload alone.
2. Communication kernel alone.
3. GEMM workload and communication kernel launched concurrently on separate
   streams.

Timing is done with CUDA events. For the overlapped case, we record:

```text
overlap_total_ms      total wall time of the overlapped region
overlap_compute_ms    compute stream elapsed time during overlap
overlap_comm_ms       comm stream elapsed time during overlap
```

Important measurement code:

```python
def _time_overlap(compute_stream, comm_stream, compute_fn, comm_fn):
    torch.cuda.synchronize()
    default_stream = torch.cuda.current_stream()
    start = _record_event(default_stream)

    compute_stream.wait_event(start)
    comm_stream.wait_event(start)

    with torch.cuda.stream(compute_stream):
        compute_start = _record_event(compute_stream)
        compute_fn()
        compute_end = _record_event(compute_stream)

    with torch.cuda.stream(comm_stream):
        comm_start = _record_event(comm_stream)
        comm_fn()
        comm_end = _record_event(comm_stream)

    default_stream.wait_event(compute_end)
    default_stream.wait_event(comm_end)
    end = _record_event(default_stream)
    end.synchronize()
```

The compute workload is the rowwise-wave expert forward workload for one wave:

```python
def compute_work():
    grouped_mm_row_offset(gemm_in, w_up_gate, batch_sizes, row_start=row_start, out=up_gate)
    swiglu_valid_prefix(up_gate, num_rows, start=row_start, out=h)
    grouped_mm_row_offset(h, w_down, batch_sizes, row_start=row_start, out=gemm_out)
```

The dispatch communication workload is:

```python
rowwise_kernels.rowwise_dispatch_put_compact(
    input_symm,
    dispatch_out,
    route_records,
    wave_offsets,
    0,
    group_name,
    nblocks=nblocks,
    pre_barrier=False,
    post_barrier=True,
)
```

The combine communication workload is:

```python
rowwise_kernels.rowwise_combine_put(
    dispatch_out,
    combine_gather,
    inverse_route_meta,
    combine_row_start,
    combine_num_rows,
    group_name,
    nblocks=nblocks,
    pre_barrier=False,
    post_barrier=True,
)
```

Notes:

- Compute and communication use independent buffers. The benchmark is testing
  resource interference, not data dependency correctness.
- Communication includes the current post `nvshmemx_barrier_on_stream`, matching
  the current wave path.
- Results are max-rank medians across 5 measured iterations.

## Commands

Dispatch-interference sweep:

```bash
bash /workspace/beaker-toolbox/run_script_remotely.sh \
  /workspace/hostfile2 \
  /workspace/tasks/june24/scratch/run_inter_node_comm_gemm_interference_node.sh
```

Combine-interference sweep:

```bash
bash /workspace/beaker-toolbox/run_script_remotely.sh \
  /workspace/hostfile2 \
  /workspace/tasks/june24/scratch/run_inter_node_comm_gemm_interference_node.sh \
  "--comm-op combine"
```

Logs:

```text
/workspace/tasks/june24/scratch/inter_node_bench/comm_gemm_interference_ib_ep16_20260625-012929_rank0.log
/workspace/tasks/june24/scratch/inter_node_bench/comm_gemm_interference_ib_ep16_20260625-013226_rank0.log
```

## Results: Dispatch PUT Interference

```text
comm_op=dispatch
world=16 tokens=16384 d=6144 hidden=6144 routes=32768 gemm_rows=32768
```

| nblocks | GEMM alone ms | comm alone ms | overlap total ms | GEMM during overlap ms | comm during overlap ms | seq ms | hidden ms | GEMM slowdown | comm slowdown |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.668 | 40.754 | 45.282 | 5.736 | 45.152 | 45.422 | 0.141 | 1.229 | 1.108 |
| 2 | 4.679 | 27.087 | 30.568 | 5.763 | 30.447 | 31.766 | 1.198 | 1.232 | 1.124 |
| 4 | 4.673 | 15.153 | 21.274 | 5.806 | 21.158 | 19.827 | -1.447 | 1.242 | 1.396 |
| 8 | 4.670 | 8.852 | 13.642 | 5.828 | 13.523 | 13.522 | -0.120 | 1.248 | 1.528 |
| 16 | 4.674 | 5.330 | 8.851 | 5.852 | 8.731 | 10.004 | 1.153 | 1.252 | 1.638 |
| 32 | 4.661 | 3.597 | 6.244 | 5.874 | 6.121 | 8.259 | 2.015 | 1.260 | 1.701 |
| 64 | 4.673 | 3.104 | 5.876 | 5.847 | 5.379 | 7.777 | 1.901 | 1.251 | 1.733 |
| 128 | 4.664 | 3.104 | 5.833 | 5.810 | 5.127 | 7.768 | 1.935 | 1.246 | 1.651 |

Observations:

- GEMM slowdown is roughly 23-26% for all nblocks values.
- nblocks=1 does not protect GEMM. It makes communication very long, and the
  overlap hides almost nothing.
- Best net overlap in this test is around nblocks=32-128.

## Results: Combine PUT Interference

```text
comm_op=combine
world=16 tokens=16384 d=6144 hidden=6144 routes=32768 gemm_rows=32768
```

| nblocks | GEMM alone ms | comm alone ms | overlap total ms | GEMM during overlap ms | comm during overlap ms | seq ms | hidden ms | GEMM slowdown | comm slowdown |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.648 | 41.706 | 46.293 | 5.724 | 46.111 | 46.354 | 0.060 | 1.232 | 1.106 |
| 2 | 4.666 | 27.442 | 30.615 | 5.739 | 30.457 | 32.108 | 1.493 | 1.230 | 1.110 |
| 4 | 4.655 | 14.554 | 21.393 | 5.784 | 21.219 | 19.209 | -2.184 | 1.242 | 1.458 |
| 8 | 4.648 | 8.165 | 14.452 | 5.800 | 14.293 | 12.813 | -1.639 | 1.248 | 1.751 |
| 16 | 4.645 | 5.145 | 9.192 | 5.851 | 9.036 | 9.790 | 0.597 | 1.260 | 1.756 |
| 32 | 4.653 | 3.720 | 6.290 | 5.876 | 6.130 | 8.373 | 2.083 | 1.263 | 1.648 |
| 64 | 4.650 | 3.011 | 5.932 | 5.907 | 5.272 | 7.661 | 1.729 | 1.270 | 1.751 |
| 128 | 4.651 | 2.908 | 5.868 | 5.843 | 5.057 | 7.560 | 1.692 | 1.256 | 1.739 |

Observations:

- Combine PUT behaves very similarly to dispatch PUT.
- GEMM slowdown remains around 23-27% across the full nblocks sweep.
- Small nblocks again mostly stretch the communication window.

## Interpretation

The hoped-for behavior was:

```text
smaller nblocks -> fewer SMs used by comm -> less GEMM interference
```

But the observed behavior is:

```text
smaller nblocks -> much longer comm runtime
smaller nblocks -> GEMM still slows by ~23%
```

So reducing CTA count does not seem to isolate the communication kernel from the
GEMM. Even a very small communication kernel footprint still slows the GEMM
substantially while it is active.

The net overlap equation is:

```text
gain = hidden communication time - GEMM slowdown - communication stretch
```

For low nblocks, communication stretch dominates. For high nblocks, the
communication is short enough that some useful overlap remains, but the GEMM
still pays a slowdown tax.

## Possible Explanations To Discuss

These are hypotheses, not conclusions:

1. The NVSHMEM PUT kernels may create enough L2/memory-system or fabric pressure
   to slow GEMMs even with few CTAs.
2. `nvshmemx_putmem_warp` may involve device-side progress or polling behavior
   that causes more interference than simple CTA occupancy suggests.
3. `nvshmemx_barrier_on_stream` may contribute to the measured comm window and
   to stream scheduling/resource effects.
4. CUDA scheduling may not partition resources in a way that protects the GEMM
   from a low-CTA communication kernel.
5. The BF16 grouped GEMMs may be sensitive to any concurrent global-memory/L2
   traffic, even if SM occupancy from the comm kernel is small.

## Questions For Expert

1. Is it expected that a low-CTA GPU-side NVSHMEM PUT kernel can slow large BF16
   GEMMs by 20-30%?
2. Is CTA count the wrong control knob? Should we instead control memory issue
   rate, warp count, NVSHMEM primitive type, or scheduling priority?
3. Does `nvshmemx_putmem_warp` on IBGDA use resources that can interfere with
   tensor-core GEMM even when SM occupancy is low?
4. Is `nvshmemx_barrier_on_stream` likely to contribute to this interference, or
   is the slowdown mostly from PUT traffic itself?
5. Are there NVSHMEM primitives or policies intended for lower-interference
   overlap with compute?
6. Would a GET-based design, NCCL-based transport, TMA/NVSHMEM TMA, or another
   backend provide more DMA-like behavior with less GEMM slowdown?
7. Are there recommended Nsight Compute metrics to confirm whether the slowdown
   is from SM occupancy, L2 contention, memory fabric contention, tensor-core
   issue reduction, or NVSHMEM progress overhead?

## Current Practical Takeaway

For this environment and shape, the current rowwise-wave overlap strategy should
not assume communication is free background work. Sequential wave execution is a
reliable baseline. Overlap should be used selectively and benchmarked, and the
current data suggests nblocks around 32-128 are better than very small nblocks
for net end-to-end time.

The next useful ablations are:

1. Repeat this benchmark with `post_barrier=False` to isolate barrier cost.
2. Profile the overlap microbench in Nsight Systems/Compute to identify the
   resource causing the GEMM slowdown.
3. Try a lower-interference communication implementation or primitive if one
   exists.
4. Test whether overlap is still useful when placed only under non-dominant
   compute phases rather than the largest GEMMs.

## 2026-06-28 Update: DeepEP V2/Gin Wave Overlap

We also tested the same overlap idea using DeepEP V2's Gin backend instead of
the OLMo rowwise NVSHMEM PUT kernels. DeepEP V2 is officially described as
lighter than DeepEP V1/NVSHMEM, with fewer SMs required for the core EP
communication path. That is true, but the benchmark result is still:

```text
separate stream-level communication kernels can overlap GEMM,
but the overlapped GEMMs get slower enough that wave loses to no-wave.
```

DeepEP README comparison points:

```text
SM90 + CX7, EP 8 x 2: 12 SMs
SM90 + CX7, EP 8 x 4:  6 SMs
SM100 + CX7, EP 8 x 2: 12 SMs
SM100 + NVLink EP 8:  24 SMs min-SM / 64 SMs max-perf
```

Our current EP16 setup is closest to `EP 8 x 2`, but the current nodes expose
mostly ConnectX-8-class 800 Gb/s HCAs in the selected HCA list:

```text
mlx5_0,1,4,5,6,11,14,15: PCI 15b3:1023, vendor_part_id=4131
mlx5_7,8,9,10:           PCI 15b3:1021, vendor_part_id=4129
```

So the README's `12 SM` point is a useful anchor, but not a hard expected
optimum for this hardware, shape, and fwd+bwd BF16 workload.

DeepEP V2 EP16 SM sweep:

```text
fixed:
  ranks=16, experts=128, top_k=8,
  tokens/rank=16384, d=8192, hidden=8192,
  forward_backward, weighting=swiglu,
  qps=129, warmup=10, iters=5,
  --sync-between-iters

wave:
  waves=4, expand_static, overlap,
  --no-deepep-wave-do-cpu-sync
```

| SM | deepep_v2 ms/iter | deepep_v2 tok/s | deepep_v2_wave ms/iter | deepep_v2_wave tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 223.644 | 1.172M | 241.820 | 1.084M |
| 6 | 194.843 | 1.345M | 200.943 | 1.305M |
| 16 | 164.972 | 1.589M | 181.638 | 1.443M |
| 32 | 155.014 | 1.691M | 172.792 | 1.517M |
| 64 | 155.632 | 1.684M | 171.959 | 1.524M |

Interpretation:

- Low-SM DeepEP V2 (`4`, `6`) works but is communication-bound here.
- No-wave improves until about `32 SMs` and then flattens.
- Wave also improves at higher SM counts, but remains slower than no-wave at
  matched SM count.
- The allocator/VMM problem was separately isolated with `--sync-between-iters`;
  this sweep is not dominated by `cuMemCreate/cuMemSetAccess` bubbles.
- The remaining problem is GEMM interference and/or wave granularity.

SM32 node0 `cuda_gpu_sum` showed the core symptom:

```text
no-wave top 3 grouped GEMM families total: 4.63 s
wave    top 3 grouped GEMM families total: 5.74 s
```

This is not a perfect kernel-for-kernel comparison because wave splits each
expert phase into four smaller grouped GEMM launches, but it is enough to show
that the wave schedule makes the aggregate GEMM region materially slower.

The current working hypothesis is that two effects are stacked:

1. four smaller per-wave grouped GEMMs are less efficient than the larger
   no-wave grouped GEMMs;
2. DeepEP dispatch/combine/copy/reduce epilogue kernels compete with GEMM for
   GPU resources when launched as independent overlapping kernels.

This does not invalidate DeepEP V2/Gin being lighter than V1/NVSHMEM. It means
that "lighter" is not the same as "free background work" for this wave schedule.
CUDA stream-level overlap is opportunistic; it does not guarantee stable
resource partitioning between comm and tensor-core GEMM.

## Design Implication

The evidence now points away from relying on naive separate-kernel overlap as
the final design. A production wave backend probably needs one of:

1. DeepEP-side changes that make epilogue/combine work overlap-friendly
   through tighter SM/resource caps or different stream placement;
2. a persistent/megakernel-style design with explicit SM-role partitioning
   between communication/progress and GEMM work;
3. an SM-free or lower-interference communication path for the normal EP case.

In other words, overlap may still be the right goal, but it likely needs
megakernel-like resource coordination rather than independent comm and GEMM
kernels racing under the CUDA scheduler.
