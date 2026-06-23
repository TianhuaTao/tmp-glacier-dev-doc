# Rowwise Static CUDA Graph Progress

Status as of 2026-05-12: paused / not pursuing right now.

## Decision

We are giving up on the rowwise static CUDA graph path for the moment.

The main barrier is the CUDA graph static-address requirement. The static
address model is manageable in a narrow non-PP run, but it becomes too
complicated once pipeline parallelism is enabled. In PP, one stage can run
multiple forwards before the matching backwards execute. Those later backwards
need the saved activations from earlier forwards. A static CUDA graph wants
stable input/output addresses, but reusing a small set of static slots risks
overwriting activations that are still needed by backward.

We tried to manage this with persistent buffers, static-address marking, fused
autograd ownership, and manual graph slots. The design kept running into one of
two bad outcomes:

- lifetime bugs, where a later forward overwrites an activation needed by a
  later backward; or
- extra staging/copy overhead to preserve addresses and lifetimes safely.

The extra copy path defeats much of the point of the CUDA graph work. Without
PP, the path could run, but reducing CPU launch overhead is most useful in the
PP case, where each rank is driving many small scheduled units and P2P actions.
So the current return on complexity is not good enough.

For now, keep the rowwise static CUDA graph work as a historical investigation,
not an active implementation direction. The next time we revisit this, the
starting point should be a PP-aware lifetime-slot design, not just another
attempt to mark more tensors static.

## Historical Goal

Build a specialized EP no-sync rowwise path for static-shape training where the
high-overhead rowwise MoE region can run under CUDA graph replay.

The target path is intentionally narrow:

- EP no-sync rowwise all-to-all.
- Static rowwise capacity.
- BF16 first, with rowwise FP8 kept structurally supported.
- No PP/TBO yet for the CUDA graph path.
- Existing generic rowwise paths should remain intact.

## Historical Path

The graph-specific path was prototyped as:

```text
/workspace/OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise_cudagraph.py
```

That file is not part of the current active backend. The current rowwise
implementation is `ep_no_sync_rowwise.py`, with block dispatch through
`OLMo-core/src/olmo_core/nn/ddp/block.py`.

Historical block wiring was in:

```text
/workspace/OLMo-core/src/olmo_core/nn/moe/v2/block.py
```

The main structure is currently:

```text
outer block forward
  -> attention / routing / capacity setup
  -> rowwise dispatch
  -> compiled static rowwise core
       routed experts -> combine
  -> shared experts
  -> merge routed/shared
  -> final norm/residual
  -> rowwise metrics
```

The inner core is compiled with:

```python
torch.compile(..., fullgraph=True, mode="reduce-overhead")
```

The optional block-level wrapper uses `fullgraph=False, mode="reduce-overhead"`
so graph breaks are allowed outside the rowwise core.

## Why A Separate Path

Trying to retrofit CUDA graph behavior directly into the regular rowwise path
was too invasive. The regular path still needs to support broader combinations
such as PP/TBO, stream overlap, lifetime leases, and non-static behavior.

The graph path can specialize aggressively without corrupting those existing
paths.

## Important Fixes So Far

### Metrics Moved To The Tail

`accumulate_ep_no_sync_rowwise_metrics()` mutates long-lived scalar buffers for
logging. Keeping that mutation in the middle of forward can split or poison the
captured graph region.

The graph path now accumulates metrics at the end of the forward, after
dispatch+routed+combine and after the final block output is formed.

### Forward DtoD Before Combine

Profiler showed a device-to-device copy after routed down projection and before
rowwise combine.

For BF16 graph path, routed experts now write the down projection directly into
the symmetric `combine_in` buffer:

```text
down_proj_out = combine_in.detach()
```

The combine autograd function has an `expert_out_is_symm` flag so it can skip
the `copy_to_symm()` publish step when the expert output is already in symmetric
storage.

### Backward DtoD Before Dispatch Backward

Profiler also showed a copy before dispatch backward. The issue was that
grouped-mm dgrad produced a normal tensor, and dispatch backward then copied it
into a symmetric buffer before `rowwise_combine_get()`.

For BF16 graph path, a separate persistent symmetric dgrad scratch buffer is now
allocated:

```text
rowwise_cudagraph_dispatch_grad_out
```

Routed up/gate grouped-mm backward writes directly into it via:

```text
up_proj_input_grad_out = dispatch_grad_out.detach()
```

Dispatch backward consumes that same symmetric buffer directly. There is still a
fallback copy for unexpected callers, but the static graph path should take the
alias branch.

This deliberately does not reuse `dispatch_out` for dgrad. Reusing
`dispatch_out` triggered AOTAutograd view/in-place correctness errors because
the dispatch output is also the custom Function output and grouped-mm input.

### Shared Expert Split Removed In Graph Path

The regular rowwise path splits shared experts into `forward1` and `forward2`
to overlap shared expert work with EP communication. Under the current CUDA graph
path, that Python stream overlap was not actually visible/reliable.

The graph path now uses one combined shared expert forward after the rowwise
core:

- BF16: `shared_experts.forward_no_nvtx(...)`
- FP8: `shared_experts_forward_rowwise_fp8(...)`

This avoids keeping up/gate shared expert activations live across the static
rowwise graph core.

### Persistent Buffers Marked Static For Inductor

Profiler showed a costly `aten::_foreach_copy_` after dispatch and before the
first grouped-mm:

```text
aten::_foreach_copy_, sizes = [[40960, 2048], [40960, 2048], []]
```

That shape matches the capacity-sized dispatched token buffer. The likely cause
is Inductor CUDAGraphTrees staging non-static graph inputs into private static
input buffers before replay.

The rowwise graph path now marks persistent per-block scratch buffers with:

```python
torch._dynamo.mark_static_address(tensor)
```

This is done only for long-lived scratch buffers whose addresses should remain
stable per block:

- `dispatch_in`
- `dispatch_out`
- `dispatch_grad_out`
- `combine_in`
- `combine_grad_out`
- `combine_out`
- `combine_gather`
- FP8 q/scales scratch buffers when present

This does not require different layers to share the same address. Each MoE block
has its own compiled callable and its own persistent buffers, so each block's
graph can specialize to that block's addresses.

Using the default `guard=False` means PyTorch should rerecord if an address
changes rather than silently replaying with a stale pointer.

### Dispatch Split Out Of The Inner Graph

Marking only the persistent backing buffer was not enough. A later profile still
showed the large staging copy because Inductor saw the dispatch custom autograd
output Tensor object, not the marked backing storage:

```text
aten::_foreach_copy_, sizes = [[40960, 2048], [40960, 2048], []]
```

The graph path now runs rowwise dispatch just outside the inner compiled core,
then marks the exact `dispatch_rank_major` Tensor returned by the custom
autograd function before calling the compiled routed+combine core.

This is a deliberate compromise:

- It removes the dispatch-output staging copy before grouped-mm.
- It keeps routed grouped-mm and rowwise combine in the useful CUDA graph
  region.
- It means the inner graph is no longer the full dispatch+routed+combine region.

The full dispatch+routed+combine graph is still the ideal end state, but likely
needs either a single larger custom/autograd boundary or a manual CUDA graph
wrapper with explicit persistent inputs.

## NVTX / Profiling Notes

NVTX Python wrappers are not Dynamo-traceable. The graph path uses a small
compile-safe wrapper that emits NVTX ranges in eager/profiling mode but drops
them while `torch.compile` is tracing.

`nsys profile -t nvtx,cuda --capture-range=cudaProfilerApi ...` works, but some
NVTX ranges inside compiled regions may not appear the way they do in eager
code. CUDA graph replay also changes what appears as individual kernel launches.

## Historical Warnings

The path produced some empty CUDA graph warnings during dry run:

```text
UserWarning: The CUDA Graph is empty.
```

Those appear to come from graph-break-heavy outer compile regions, not from the
static dispatch+routed+combine core itself.

FA4/CUTE also emits Dynamo warnings around untraceable wrappers. The block-level
compile currently allows graph breaks to tolerate this.

## Historical Validation

Repeated smoke command:

```bash
torchrun --rdzv-endpoint=localhost:18395 --nproc-per-node 2 \
  /workspace/OLMo-core/src/scripts/train/OLMoE3-dev-260429-l003-dbg.py \
  train OLMoE3-dev-260429-l003-dbg localhost
```

The run has repeatedly reached step 20+ with finite metrics. A representative
post-dispatch-split run reached step 50 before manual cleanup:

```text
step 50:
  train/CE loss = 11.59
  optim/total grad norm = 5.187
  optim/step skipped = 0.0
```

The profile written at:

```text
/tmp/olmo-rowwise-split-copy-check.nsys-rep
```

and exported to:

```text
/tmp/olmo-rowwise-split-copy-check.sqlite
```

showed:

```text
aten::_foreach_copy_ total count = 4096
aten::_foreach_copy_ with [40960, 2048] = 0
```

The largest remaining `_foreach_copy_` events are attention/block-level graph
input staging, for example FA4 backward q/k/v-shaped tensors:

```text
[[1, 8192, 4, 128], [1, 8192, 16, 128], [1, 8192, 4, 128], ...]
```

and block hidden-state-shaped tensors:

```text
[[1, 8192, 2048], [1, 8192, 2048], []]
```

Those are separate from the original dispatch-to-grouped-mm copy.

Historical syntax/format checks used at the time. The graph-specific file is
retired and may no longer exist in the current tree:

```bash
python -m py_compile src/olmo_core/nn/moe/v2/ep_no_sync_rowwise_cudagraph.py
python -m py_compile src/olmo_core/nn/moe/v2/fp8.py
git diff --check
```

## Deferred Items

These are not active work items anymore. They are the items that would need a
new design if this direction is reopened:

1. Design PP-aware graph lifetime slots first. The slot allocator must know how
   many forwards can be live before backward consumes their activations for each
   PP schedule.
2. Prove that slot ownership avoids both activation overwrite and excessive
   staging copies.
3. Decide whether the graph boundary is a lower-level opaque custom op, a
   manual CUDA graph inside fused autograd, or a broader scheduler-owned graph.
4. Work out whether attention and shared experts should be outside the graph
   permanently, rather than trying to graph the whole block.
5. Add an FP8 smoke only after the BF16 PP lifetime model is correct.

## Mental Model

The useful graph region from the experiments was not "the whole block." It was
the static routed+combine MoE core:

```text
routed grouped-mm/SwiGLU/grouped-mm -> rowwise combine
```

Everything else could be compiled with graph breaks allowed, but the main CPU
launch-overhead win would have needed the rowwise core to replay as a stable
CUDA graph region under PP without unsafe activation reuse or large staging
copies. That is the part we do not currently have.

## 2026-05-10 Fused Autograd Experiment

Added an experimental BF16-only fused autograd path, gated by:

```python
ep_no_sync_rowwise_fused_autograd=True
```

This flag/path is retired historical context, not a current launch knob.

The intent is to make this sequence one explicit autograd ownership boundary:

```text
rowwise dispatch -> up/gate grouped-mm -> SwiGLU -> down grouped-mm -> rowwise combine
```

The split CUDA-graph path was available as the baseline when
`ep_no_sync_rowwise_fused_autograd=False`.

That split CUDA-graph baseline is also retired; use the normal rowwise
`ExpertParallelConfig(path="rowwise_nvshmem")` path for current work.

Important AOTAutograd finding: compiling the fused Python `autograd.Function`
with `fullgraph=True, mode="reduce-overhead"` is not currently viable. AOT traces
through the function and turns every scratch tensor read from `ctx` in backward
into a staged forward output. In generated Inductor code this showed up as
full-capacity clones such as:

```text
aten.as_strided/clone of up_gate_buf [40960, 4096]
```

That both defeats the explicit lifetime ownership model and can trip illegal
memory access during Inductor/Triton autotuning. The current implementation keeps
the fused autograd function opaque to AOTAutograd and leaves the split static
core as the compiled CUDA-graph baseline.

PP smoke result after making fused autograd opaque:

```bash
PYTHONPATH=/workspace/OLMo-core/src:$PYTHONPATH \
torchrun --rdzv-endpoint=localhost:18395 --nproc-per-node 4 \
  /workspace/OLMo-core/src/scripts/train/OLMoE3-dev-260429-l003-dbg.py \
  train OLMoE3-dev-260429-l003-dbg localhost
```

Result:

```text
dry-run complete
step 10:
  train/CE loss = 11.62
  optim/total grad norm = 5.180
  optim/step skipped = 0.0
step 20:
  train/CE loss = 11.62
  optim/total grad norm = 4.826
  optim/step skipped = 0.0
step 30:
  train/CE loss = 11.61
  optim/total grad norm = 5.277
  optim/step skipped = 0.0
```

The run was manually interrupted after enough signal and saved a debug
checkpoint at step 31 during shutdown.

Next design step: if we want this fused autograd boundary to regain CUDA graph
replay, do not re-enable AOT tracing through the Python autograd function. Use
either a lower-level opaque custom op boundary, or a manual CUDA graph inside the
custom autograd region with explicit per-microbatch/lifetime-buffer slots.

### Manual Forward Graph Follow-up

The fused BF16 autograd path now owns a manual CUDA graph for the forward
rowwise region:

```text
static input copies
  -> rowwise dispatch
  -> up/gate grouped-mm
  -> SwiGLU
  -> down grouped-mm
  -> rowwise combine
```

The graph lives in the same cyclic local slot as the fused `up_gate`/`h`
scratch. It records against the slot-owned symmetric buffers, weight addresses,
and static route/input staging tensors. On each replay, the live microbatch input
and routing metadata are copied into the static staging tensors first. This is
the explicit tradeoff: one stable DtoD staging copy for graph safety, instead of
letting CUDAGraphTrees own and potentially overwrite PP activations.

Backward is still the explicit Python custom backward for now. Do not let
AOTAutograd trace through it; backward graphing needs a separate design for
returned `grad_input` and weight-gradient lifetimes.

PP smoke after adding the manual forward graph:

```text
dry-run complete
step 10:
  train/CE loss = 11.62
  optim/total grad norm = 5.181
  optim/step skipped = 0.0
step 20:
  train/CE loss = 11.62
  optim/total grad norm = 4.826
  optim/step skipped = 0.0
step 30:
  train/CE loss = 11.61
  optim/total grad norm = 5.276
  optim/step skipped = 0.0
step 40:
  train/CE loss = 11.59
  optim/total grad norm = 4.897
  optim/step skipped = 0.0
```

The run was manually interrupted and saved a debug checkpoint at step 41 during
shutdown.

### PP=1 Nested Capture Fix

With `PP_DIM=1`, `USE_ROWWISE_BLOCK_CUDA_GRAPH=True`, and
`USE_ROWWISE_FUSED_AUTOGRAD=True`, the non-PP path originally tried to put a
block-level Inductor `reduce-overhead` CUDA graph around the fused manual MoE
CUDA graph. That caused nested capture: Inductor attempted to cudagraphify
`_rowwise_fused_bf16_forward_ops` while `torch.cuda.graph(...)` was already
capturing, then hit an internal `torch.cuda.synchronize()` and failed with
`cudaErrorStreamCaptureUnsupported`.

Current rule: when fused rowwise autograd is enabled, the fused MoE region owns
CUDA graph capture. The surrounding block and attention helpers may still be
compiled, but with Inductor CUDA graphs disabled. This keeps the PP-compatible
buffer lifetime model and avoids stacking CUDAGraphTrees on top of the manual
graph.

PP=1 smoke after the guard:

```text
torchrun --rdzv-endpoint=localhost:18395 --nproc-per-node 2 \
  /workspace/OLMo-core/src/scripts/train/OLMoE3-dev-260429-l003-dbg.py \
  train OLMoE3-dev-260429-l003-dbg localhost

dry-run complete
```
