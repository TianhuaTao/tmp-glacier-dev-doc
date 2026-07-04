# DeepEP Wave Overlap Stretch And Fine-Grained Control

Date: 2026-07-03

## Scope

This note captures the current DeepEP+wave overlap question:

```text
Can we overlap DeepEP dispatch/combine with grouped expert GEMMs without
stretching the GEMMs enough to erase the benefit?
```

The immediate observation came from source-token-major DeepEP waves. In the
no-wave profile, `RoutedExperts.forward` was about `6.396 ms`. In the 4-wave
profile, the per-wave expert regions were roughly:

```text
2.62 ms, 2.16 ms, 2.18 ms, 2.18 ms
```

The waves are smaller, but each wave's GEMM region can get longer when
overlapped with communication. The first wave appears to overlap later-wave
dispatch and epilogue work. Later waves appear to overlap previous-wave combine
and epilogue work. A later refinement of this hypothesis is that the stretch is
not only from the DeepEP copy/reduce epilogue kernels; the main
`hybrid_dispatch_impl` and `hybrid_combine_impl` kernels themselves are large
enough to interfere with GEMM.

This note describes what we have, what CUTLASS and DeepEP source show, and what
that means for stream-level overlap versus kernel-level control.

Related notes:

- `expert_parallel/backends/deepep_deepgemm_mega_moe_vs_olmo_rowwise.md`
- `expert_parallel/backends/olmo_rowwise_ep_vs_deepep.md`
- `expert_parallel/nvshmem/gemm_comm_overlap_interference_report.md`

## Current DeepEP Wave Setup

The current benchmark path lives in:

```text
/workspace/OLMo-core/src/scripts/train/benchmark/wave_ep_moe_bench.py
/workspace/OLMo-core/src/scripts/train/benchmark/deepep_v2_case.py
/workspace/OLMo-core/src/scripts/train/benchmark/deepep_v2_wave.py
/workspace/OLMo-core/src/scripts/train/benchmark/deepep_v2_core.py
```

The current direction is source-token-major waves:

```text
wave 0: all local experts, first 1/4 of source tokens
wave 1: all local experts, second 1/4 of source tokens
wave 2: all local experts, third 1/4 of source tokens
wave 3: all local experts, fourth 1/4 of source tokens
```

This replaced an expert-major DeepEP wave idea. The reason is traffic: with
expert-major waves, a token that routes to several experts on the same rank may
be sent multiple times across waves. No-wave DeepEP can send that token once to
the rank and expand locally. Source-token-major waves preserve that rank-dedup
property more naturally because each source-token chunk can still activate all
local experts.

The benchmark path has already added several controls that matter for overlap
experiments:

- static DeepEP shapes for benchmark repeatability
- EP=32 and total experts=256 in the 4-node benchmark shape
- 4 waves, so each rank has 8 local experts and each source-token-major wave
  still covers all 8 local experts
- MXFP8 dispatch support in the DeepEP benchmark path
- optional DeepEP wave workspace reuse to avoid allocator/VMM bubbles
- `previous_event_before_epilogue` plumbing for delaying DeepEP epilogue work
- NVTX ranges for wave regions and profile analysis

The profile outputs from this thread were written under:

```text
/workspace/tasks/jul3/scratch/profiles
```

## What CUTLASS Shows

The relevant OLMo grouped-MM instantiation is:

```text
/workspace/OLMo-core/src/olmo_core/kernels/cuda/grouped_mm_row_offset.cu
```

The profile symbol maps to the SM100 CUTLASS grouped GEMM path in:

```text
/workspace/ref/cutlass/include/cutlass/gemm/kernel/sm100_gemm_array_tma_warpspecialized.hpp
/workspace/ref/cutlass/include/cutlass/gemm/kernel/sm100_tile_scheduler_group.hpp
/workspace/ref/cutlass/include/cutlass/gemm/collective/sm100_mma_array_warpspecialized.hpp
```

The OLMo wrapper builds:

```text
ProblemShape = cutlass::gemm::GroupProblemShape<(M, N, K)>
TileShape    = (TB_M, TB_N, TB_K)
ClusterShape = (2, 1, 1)
Kernel       = GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue>
```

In Nsight Systems this appears as one blunt CUTLASS kernel. In CUTLASS source,
it is internally split into warp roles:

```text
MMA
Sched
MainloopLoad
EpilogueLoad
Epilogue
TensorMapUpdater, when async tensor-map update is enabled
```

The kernel is a persistent grouped GEMM. The scheduler hands out output tiles;
mainloop-load warps issue TMA loads; MMA warps consume them; epilogue warps
store accumulator tiles. The SM100 grouped scheduler wraps the SM90 group
scheduler and, for grouped GEMM, often launches the largest grid it can because
problem shapes may be device-side. Each assigned work tile covers the full K
loop for that output tile.

Important implication:

```text
Nsight's single GEMM duration hides internal phase pressure.
```

At the beginning of the GEMM, the persistent scheduler can keep many CTAs and
warp roles busy. A concurrent DeepEP kernel can stretch this region by
competing for SM issue slots, TMA/copy machinery, L2, memory fabric, and runtime
scheduling resources. Near the tail, there are fewer remaining work tiles, so
external overlap may hurt less. This matches the profile observation that
overlap at the beginning of GEMM stretches it more than overlap near the tail.

CUTLASS source lets us infer structure, but not exact timing. For timing, we
need profiles or explicit instrumentation. A useful model is:

```text
tiles ~= sum_experts ceil(tokens_for_expert / TB_M) * ceil(N / TB_N)
```

Once remaining tiles fall below the resident CTA/cluster capacity, the GEMM is
in its tail. That tail window is the most plausible place to hide external
communication.

## What DeepEP Shows

The relevant DeepEP source tree is:

```text
/workspace/DeepEP
```

The elastic JIT kernels of interest are:

```text
deep_ep::elastic::hybrid_dispatch_impl
deep_ep::elastic::dispatch_copy_epilogue_impl
deep_ep::elastic::hybrid_combine_impl
deep_ep::elastic::combine_reduce_epilogue_impl
```

The JIT launch wrappers live in:

```text
/workspace/DeepEP/csrc/kernels/elastic/dispatch.hpp
/workspace/DeepEP/csrc/kernels/elastic/combine.hpp
/workspace/DeepEP/csrc/jit/launch_runtime.hpp
```

### Dispatch

`hybrid_dispatch_impl` is not just a setup kernel. It performs:

- notification/counting work
- shared-memory and global reductions
- prefix sums for receive counts and expert counts
- scale-out Gin puts
- scale-up forwarding
- TMA loads and stores
- per-channel tail updates
- global barriers

It launches as a cooperative kernel with a configured SM count and cluster dim
2 in the hybrid path. Near the end it calls:

```text
cudaTriggerProgrammaticLaunchCompletion()
```

The dependent epilogue kernel, `dispatch_copy_epilogue_impl`, starts with:

```text
cudaGridDependencySynchronize()
```

Then it copies from DeepEP communication buffers into the receive tensors and
metadata layouts. In expanded mode it also uses per-expert prefix counters to
place rows into expanded expert layout.

So dispatch already has a coarse PDL split:

```text
hybrid_dispatch_impl
  -> trigger near end
dispatch_copy_epilogue_impl
  -> wait on grid dependency
  -> full-grid copy/layout epilogue
```

This is useful, but it is not fine-grained per-token or per-channel readiness.

### Combine

`hybrid_combine_impl` is also a substantial kernel. It performs:

- scale-up local movement
- optional local reduction with `combine_reduce`
- TMA loads and stores
- Gin puts for scale-out forwarding
- tail polling and tail updates
- scale-out wait/flush behavior

The combine implementation already overlaps some internal operations, such as
TMA stores, reduction, and RDMA puts. However, in the inspected hybrid combine
source, the kernel ends with:

```text
// No barrier at epilogue
```

and we did not see an explicit `cudaTriggerProgrammaticLaunchCompletion()` in
`hybrid_combine_impl`.

The dependent `combine_reduce_epilogue_impl` starts with:

```text
cudaGridDependencySynchronize()
```

Then it reads top-k/rank slots from the reduce buffer, performs BF16 vector
reduction through `combine_reduce`, and writes `combined_x` plus optional
combined top-k weights.

The current combine epilogue is therefore a full memory/reduction kernel over
BF16 vectors. On SM100, `CombineVecTraits` currently chooses `int4` vectors;
the `longlong4_t` path is present but disabled due to observed degradation.

### Main Comm Kernels Matter Too

The important conclusion from reading DeepEP is:

```text
The main dispatch/combine kernels can stretch GEMM, not only the epilogue
kernels.
```

The main kernels consume GPU resources for long enough that they can directly
interfere with the CUTLASS grouped GEMM. The epilogue kernels are still
important, especially because they are full-grid copy/reduce kernels, but they
are not the only plausible source of stretch.

## Why Blunt Stream-Level Overlap Is Fragile

CUDA stream overlap gives concurrency, not a performance contract.

When we launch DeepEP dispatch/combine and CUTLASS grouped GEMM on different
streams, the runtime may overlap them, but it does not know that the beginning
of the GEMM is the most sensitive region and the tail is safer. It also does
not partition L2, copy/TMA pressure, memory fabric, or scheduler resources in a
way that preserves the standalone GEMM runtime.

The wave schedule wants this:

```text
dispatch wave i+1 hidden under GEMM wave i
combine wave i-1 hidden under GEMM wave i
```

But the profiles suggest this often becomes:

```text
GEMM wave i is stretched by dispatch/combine/epilogue work from other waves
```

That does not mean overlap is impossible. It means stream-level overlap is too
blunt to place communication only in the lower-pressure parts of the GEMM.
Chunking the model into waves also makes the grouped GEMMs smaller, which can
add launch/scheduler/shape overhead even before resource contention.

Source-token-major waves reduce the rank-dedup traffic problem of expert-major
waves, but they do not solve GPU resource contention.

## Kernel-Level Fine-Grained Control

There are several levels of control, from practical to very invasive.

### Whole-kernel gating

Use events to decide when DeepEP kernels may begin. This can test whether the
main comm kernels or only epilogues are responsible:

```text
variant A: current overlap
variant B: delay only DeepEP epilogues until GEMM tail/end
variant C: delay entire DeepEP dispatch/combine until GEMM tail/end
variant D: no overlap
```

This is the lowest-risk experiment and should be done before deeper kernel
work.

### SM and warp caps

DeepEP already exposes an SM count for the main kernels. The epilogues choose
warps based on shared-memory capacity and launch over the configured SM count.
We should profile separate caps for:

```text
main dispatch/combine SMs
dispatch copy epilogue SMs/warps
combine reduce epilogue SMs/warps
```

A smaller cap may reduce GEMM stretch but lengthen communication. The useful
objective is not fastest communication alone; it is best end-to-end overlap:

```text
gain = hidden communication time - GEMM stretch - communication stretch
```

### Chunked epilogues

The current epilogues are full-grid kernels over the whole receive/reduce
range. Splitting them into token or channel chunks would let the scheduler run
only a bounded amount of copy/reduce work during a chosen GEMM window.

This is more control than stream overlap, but still much simpler than merging
GEMM and DeepEP into one kernel.

### Better PDL trigger placement

Dispatch already has a PDL trigger near the end of `hybrid_dispatch_impl`.
Combine appears less explicit in the inspected source. If combine can publish a
safe trigger point before final cleanup, the reduce epilogue could begin with
more intentional overlap.

However, PDL is still mostly a dependency/launch mechanism. It can overlap two
dependent kernels, but it does not automatically provide per-tile scheduling
with the GEMM. It helps only if the trigger is placed at a phase boundary that
does not create too much contention.

### Per-channel or per-token readiness

DeepEP already has channel tails and linked-list style metadata in the main
kernels. In principle, an epilogue could consume ready channels/tokens instead
of waiting for global completion.

This is the first design that starts to look like fine-grained kernel-level
control. It would need careful correctness around:

- visibility of TMA stores and Gin puts
- per-channel readiness counters
- expanded layout prefix counters
- deterministic metadata writes
- reverse-handle reuse for backward

### Megakernel-style scheduling

A true megakernel would co-schedule:

```text
dispatch/pull
expert grouped GEMM
SwiGLU
down grouped GEMM
combine/reduce
```

inside one persistent kernel or a tightly controlled kernel family. This is how
DeepGEMM Mega MoE gets real wave control: waves are an in-kernel scheduling
unit, not a host-side stream loop.

For DeepEP+CUTLASS, this would be a new kernel design. CUTLASS grouped GEMM and
DeepEP comm kernels each assume their own persistent scheduling model. Combining
them would mean rewriting one or both sides around a shared scheduler or
explicit SM-role partitioning.

## Suggested Next Experiments

1. Profile four gating variants:

```text
current overlap
epilogues delayed
main comm delayed
fully sequential
```

2. Add or refine NVTX ranges around DeepEP main-kernel phases if practical:

```text
notify/count
scale-out
scale-up
barrier
copy epilogue
reduce epilogue
```

NVTX cannot annotate inside a running CUDA kernel without code changes, but it
can separate host-level launches and wrapper phases. For kernel-internal phase
timing, use source instrumentation or Nsight Compute metrics.

3. Run a DeepEP main-kernel SM sweep separately from epilogue SM/warp caps.

4. Estimate CUTLASS tile pressure per wave:

```text
for each expert:
  tiles_m = ceil(tokens_for_expert / TB_M)
  tiles_n = ceil(N / TB_N)
  tiles += tiles_m * tiles_n
```

Use this to predict the GEMM tail window and test whether delaying comm until
that window reduces stretch.

5. Compare source-token-major wave against no-wave DeepEP with:

```text
same static shapes
same dispatch dtype
same workspace reuse
same warmup/iteration count
same profile collection
```

The wave design should only survive if it beats no-wave after accounting for
GEMM stretch, communication stretch, extra launch count, and any traffic
changes.

## Current Takeaway

The current evidence points away from relying on naive stream-level overlap as
the final design.

DeepEP V2/Gin can be lighter than NVSHMEM rowwise communication, and
source-token-major waves are better than expert-major waves for DeepEP traffic.
But lighter communication is not free background work. The main
dispatch/combine kernels and the epilogue kernels can all contend with CUTLASS
grouped GEMM.

The practical next step is not a full megakernel. It is to isolate the source
of stretch, then add explicit scheduling control:

```text
delay or cap main comm
delay or cap epilogues
chunk epilogues
place work near GEMM tail
```

If those controls cannot recover the lost time, then a persistent
kernel-level design with shared scheduling is the more honest direction.
