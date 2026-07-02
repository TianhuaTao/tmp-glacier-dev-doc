# CUDA Graphs for a Training Runtime

> Scope: these notes are aimed at someone building a custom high-performance training codebase with static shapes, pipeline parallelism, microbatching, and possibly FP8/MXFP8. The focus is not “how to call `torch.cuda.graph` once,” but why CUDA Graph support becomes part of the training runtime.

## 0. Executive summary

CUDA Graphs are useful because they move repeated CPU-side work out of the hot path. In eager PyTorch, every iteration still asks the CPU to execute Python/C++ dispatch, allocator bookkeeping, kernel-launch setup, library wrappers, and sometimes communication/runtime bookkeeping. A CUDA Graph records a fixed sequence/DAG of GPU work once, then replays it with a single graph launch.

The price is that CUDA Graphs freeze the launch topology and kernel arguments. Pointer arguments are part of the recorded kernel arguments, so the graph reuses the same GPU virtual addresses on every replay. PyTorch therefore captures graph allocations into graph-private memory pools. During replay, the graph uses the already-reserved addresses; captured intermediates are not reallocated by the PyTorch allocator.

For simple single-forward/single-backward training, PyTorch’s automatic CUDA Graph support or `torch.cuda.make_graphed_callables()` can be enough. For 1F1B pipeline training, it is usually not enough to “compile a forward with CUDA Graphs.” Pipeline schedules intentionally keep several microbatch forward contexts live at once. If one graph slot is reused for `F(mb1)` before `B(mb0)` consumes `F(mb0)`’s saved activations, the next replay overwrites the old saved context.

Megatron’s solution is therefore not just “turn on `torch.compile(mode="reduce-overhead")`.” Megatron has a graph-aware runtime: per-layer or full-iteration graph modes, static buffers, graph pools, forward/backward graph runners, pipeline execution-order capture, and microbatch-slot liveness. For a custom codebase, the most robust architecture is to separate:

```text
torch.compile / Inductor:
    kernel fusion, Triton codegen, autotuning

manual CUDA Graph manager:
    fixed-address replay, static buffers, graph pools,
    microbatch slots, forward/backward capture, PP schedule liveness
```

A good practical stack is often:

```python
compiled_layer = torch.compile(layer, mode="max-autotune-no-cudagraphs")
# warm up until compilation/autotuning/lazy init is complete
# then manually capture the compiled CUDA work with torch.cuda.CUDAGraph
```

This preserves compiler fusion while avoiding hidden CUDA Graph lifetime behavior that does not understand your pipeline scheduler.

---

## 1. What problem CUDA Graphs solve

A training step may launch many GPU operations: GEMMs, layernorms, softmaxes, pointwise kernels, reductions, FP8 quantization kernels, collectives, dispatch/combine kernels, and optimizer-adjacent work. When kernels are small or the model is heavily distributed, the CPU can become a bottleneck even when the GPU kernels themselves are fast.

In eager execution, the CPU repeatedly performs:

```text
Python frame execution
PyTorch dispatcher / autograd bookkeeping
allocator bookkeeping
cuBLAS/cuDNN/NCCL wrapper calls
CUDA driver kernel-launch setup
```

CUDA Graph replay changes the hot path from:

```text
CPU launches kernel 1
CPU launches kernel 2
CPU launches kernel 3
...
```

to:

```text
CPU calls cudaGraphLaunch(graph_exec)
CUDA runtime/driver/GPU scheduling machinery executes the recorded DAG
```

The GPU operations do not usually “call each other” directly. The graph is a recorded DAG of kernel, memcpy, memset, event, and dependency nodes. On replay, the host submits the graph executable; the CUDA runtime/driver schedules nodes according to dependencies.

PyTorch’s CUDA documentation describes this directly: graph replay runs the same kernels with the same arguments, pointer arguments use the same addresses, and under the hood replay submits the graph’s work with a single `cudaGraphLaunch` call.

---

## 2. Why CUDA Graphs need stable addresses

A CUDA kernel launch contains raw pointer arguments. During graph capture, CUDA records those launch parameters. On replay, the graph does not rerun Python to reconstruct tensors and kernel arguments; it reuses the captured launch parameters.

A simplified captured trace might look like:

```text
kernel_layernorm<<<grid, block>>>(ptr_x, ptr_mean, ptr_var, ptr_y, ...)
kernel_gemm_epilogue<<<grid, block>>>(ptr_y, ptr_w, ptr_tmp, ptr_out, ...)
memcpy_async(ptr_dst, ptr_src, nbytes)
```

Those `ptr_*` values are part of the captured node parameters. The data stored at those addresses may change each iteration, but the addresses themselves must remain valid and must still refer to the intended buffers.

Therefore, this is wrong:

```python
x = torch.empty(shape, device="cuda")
with torch.cuda.graph(g):
    y = f(x)

# Later
x = torch.empty(shape, device="cuda")  # new address
g.replay()                             # graph still reads the old address
```

The normal pattern is:

```python
static_x = torch.empty(shape, device="cuda")

with torch.cuda.graph(g):
    static_y = f(static_x)

for real_x in loader:
    static_x.copy_(real_x)   # same address, new contents
    g.replay()
    use(static_y)
```

Static addresses are not an arbitrary PyTorch limitation; they fall out of what the CUDA Graph replay path is optimizing away. The replay path skips CPU-side reconstruction of kernel arguments.

---

## 3. How PyTorch keeps graph addresses valid

PyTorch’s CUDA caching allocator is graph-aware. During capture, allocations that occur inside the graph are satisfied from a graph-private memory pool. That private pool remains alive as long as the graph and tensors created during capture remain alive.

The important distinction is:

```text
allocated:
    a live PyTorch Tensor object owns this storage

reserved:
    the caching allocator is holding GPU memory and will not give it
    to unrelated allocations
```

Captured temporary tensors may have no live Python object after capture, but their storage can remain reserved in the graph pool because future replays need the same addresses.

During graph replay, PyTorch does not rerun allocation/free events for captured intermediates. Replay invokes the recorded GPU work. In PyTorch’s CUDAGraph Trees documentation: during recording, memory is accounted for, allocated, and freed like eager execution; on replay, only kernels are invoked, and the allocator is not updated.

This means:

```text
capture:
    allocator chooses addresses once
    graph records kernels using those addresses
    graph-private pool reserves the memory

replay:
    graph uses those addresses directly
    no PyTorch allocation search for captured temporaries
```

---

## 4. Memory model: addresses, storage, values, and lifetimes

A useful mental model has three layers:

```text
Python Tensor object:
    metadata: sizes, strides, dtype, device, storage offset

GPU storage/address:
    data pointer and allocation backing the tensor

logical value:
    the activation/temporary/data currently stored at that address
```

CUDA Graphs make storage addresses persistent. They do not make every logical value persistent forever.

Example inside a single full graph:

```text
F(mb0) writes activation for mb0 into address A
F(mb1) writes activation for mb1 into address B
B(mb0) reads activation for mb0 from address A
F(mb2) may now reuse address A
B(mb1) reads activation for mb1 from address B
B(mb2) reads activation for mb2 from address A
```

Address `A` is long-lived because the graph will use it every replay. The value “activation for mb0” is only live until `B(mb0)` consumes it.

Therefore:

```text
CUDA Graph freezes pointer identities, not tensor values.
Memory cost is governed by peak live storage and pool isolation,
not by the number of logical tensor names in Python code.
```

### 4.1 If a graph touches 100 tensors, does that mean 100 addresses?

Roughly yes: if 100 distinct storages are passed to captured kernels, the graph has captured those pointer arguments. But this does not automatically mean 100 extra allocations.

Cases:

```text
100 parameter tensors:
    graph records parameter addresses;
    parameters already exist;
    graph does not duplicate them.

100 sequential temporaries, one live at a time:
    allocator may reuse the same block inside the capture;
    memory closer to peak live temporary size.

100 saved activations all live until backward:
    need storage for the live set;
    graph did not create this need, training liveness did.
```

### 4.2 Separate graph pools vs a shared pool

By default, separate captures use separate graph-private pools. If graph 1 needs a 20 GB temporary peak and graph 2 needs a 20 GB temporary peak, you may reserve about 40 GB even if graph 1 and graph 2 never need those temporaries simultaneously.

```text
graph1 private pool: 20 GB reserved
graph2 private pool: 20 GB reserved
total:               ~40 GB reserved
```

With a shared pool, the same example can be closer to:

```text
shared graph pool: ~20 GB plus live outputs/activations
```

But shared pools are only correct under strict rules:

```text
capture order == replay order
no concurrent replay of graphs sharing the pool
no output/activation is overwritten while still needed
```

This is why a graph manager needs execution-order knowledge. The allocator cannot infer your pipeline schedule after the fact.

---

## 5. Why naïve forward-only graphing breaks pipeline training

A common failing pattern is:

```python
y0 = graphed_forward(x0)
y1 = graphed_forward(x1)
loss0.backward()
```

If `graphed_forward` has one static activation context, then the second replay can overwrite the saved tensors from the first replay. The backward for `y0` may then read corrupted saved activations.

For 1F1B pipeline parallelism, this is not a corner case. A local stage intentionally runs several forwards before the corresponding backwards arrive:

```text
warmup:
    F(mb0)
    F(mb1)
    F(mb2)

steady 1F1B:
    B(mb0)
    F(mb3)
    B(mb1)
    F(mb4)
    ...

cooldown:
    B(remaining microbatches)
```

The invariant is:

```text
A forward activation slot is reusable only after the backward
that consumes that slot has replayed.
```

Megatron’s MoE paper states this exact problem for pipeline parallelism: if microbatches share a graph, a later microbatch forward can overwrite an earlier microbatch’s saved context before the earlier backward executes, causing memory corruption.

---

## 6. Full-iteration graphing and 1F1B

Full-iteration graphing can work with 1F1B, but it changes the captured unit.

Instead of capturing:

```text
one forward
```

you capture:

```text
warmup forwards
steady 1F1B
cooldown backwards
```

as one fixed local training step.

This is safe because the captured schedule includes the writes, reads, and reuses in the correct order. Short-lived tensors do not become logically live for the whole iteration. Their addresses remain part of the graph’s persistent arena, but their values are dead after their last use.

Full-iteration graphing is strict:

```text
fixed microbatch count
fixed schedule
fixed shapes
fixed communication order
no CPU syncs inside capture
no `.item()` / NaN checks inside capture
optimizer usually outside the graph
all graph-visible buffers must have stable addresses
```

It can give the largest CPU-overhead reduction, but it is less incremental and harder to debug than layer-wise graphing.

---

## 7. Layer-wise graphing

Layer-wise graphing captures below the full training step, typically at the `TransformerLayer` boundary or at selected subregions inside a layer.

Conceptual modes:

```text
full-iteration graph:
    one graph for the whole local forward/backward training iteration

layer-wise graph:
    graphs around each TransformerLayer / block

partial layer-wise graph:
    graphs around selected layer subregions
    e.g. attention, dense MLP, MoE router, MoE preprocess
```

For training, “one layer graph” usually means at least:

```text
forward CUDA graph
backward CUDA graph
```

For pipeline parallelism, it may mean multiple graph runners/slots per layer, one for each outstanding live microbatch context.

A dense layer might be captured as:

```text
Layer L:
    fwd graph: attention + MLP
    bwd graph: backward for attention + MLP
```

A partial MoE layer might be captured as:

```text
Layer L:
    graph: attention
    graph: router / preprocess
    eager: dynamic expert dispatch, expert GEMM, combine
```

The graph executable is generally not shared across layers because different layers have different parameter addresses and module state. However, memory pools and static buffers may be shared or reused across layers if the graph manager can guarantee capture/replay order and non-overlapping lifetimes.

---

## 8. Megatron’s CUDA Graph architecture

Megatron does not rely on `torch.compile` for its CUDA Graph training support. Megatron-LM exposes three CUDA Graph implementations:

```text
local:
    MCore CudaGraphManager
    per-layer training mode
    optionally restricted to modules such as attn/mlp/moe_router/moe_preprocess

transformer_engine:
    Transformer Engine make_graphed_callables path
    also per-layer / selected-module capture

full_iteration:
    MCore FullCudaGraphWrapper
    one graph per training iteration, excluding optimizer
```

The important architectural point is that Megatron’s CUDA Graph support is integrated with its training schedules. The pipeline runtime drives warmup, capture, and replay. The graph system knows the execution order and can allocate graph runners/static buffers accordingly.

Megatron-style graph support is closer to:

```python
runner = graph_manager.get_runner(layer_id, microbatch_slot)
runner.replay_forward(...)
...
runner.replay_backward(...)
```

than to:

```python
model = torch.compile(model, mode="reduce-overhead")
```

This is analogous to Megatron building its own distributed runtime instead of treating PyTorch DDP as the only abstraction boundary: the runtime needs knowledge of tensor/model/pipeline/expert parallelism, microbatching, communication overlap, FP8 state, and activation lifetime.

---

## 9. `torch.compile` vs CUDA Graphs

These are different layers.

```text
torch.compile / Inductor:
    captures Python/PyTorch programs into compiler IR
    fuses ops
    generates Triton/template kernels
    autotunes matmul/conv implementations
    may optionally wrap compiled regions in CUDA Graphs

CUDA Graph:
    records CUDA work after kernels already exist
    replays the same launch topology and pointer arguments
    reduces CPU launch/allocator/driver overhead
```

`torch.compile(mode="reduce-overhead")` uses CUDA Graphs to reduce Python overhead. `torch.compile(mode="max-autotune")` enables CUDA Graphs by default on GPU. `torch.compile(mode="max-autotune-no-cudagraphs")` keeps the max-autotune compiler path but disables the automatic CUDA Graph part.

For a custom pipeline training runtime, a good default is:

```python
compiled_layer = torch.compile(layer, mode="max-autotune-no-cudagraphs")
```

Then manually capture the compiled layer or schedule using your own CUDA Graph manager.

Why this order?

```text
1. torch.compile lowers/fuses/generates better kernels.
2. warmup triggers compilation, autotuning, cuBLAS/Triton lazy init.
3. manual CUDA Graph capture records the resulting CUDA work.
```

This avoids nested/hidden CUDA Graph lifetime management from `torch.compile` while preserving compiler fusion.

---

## 10. `make_graphed_callables()` and when it is enough

`torch.cuda.make_graphed_callables()` wraps functions/modules so the forward runs as a CUDA Graph inside a single autograd node, and the appended backward node runs the callable’s backward work as a CUDA Graph. It is a useful high-level building block because it handles warmup, forward/backward capture, and some memory-pool sharing.

It is often enough for:

```text
single-stage training
static shapes
simple forward/backward order
drop-in replacement modules
no complex pipeline liveness
```

It is not, by itself, a full solution for arbitrary 1F1B scheduling. The wrapper does not know that `mb0`’s activations are live while `mb1`, `mb2`, ... forwards run. You still need a scheduler-level mapping:

```text
(layer_id, microbatch_id) -> graph slot
```

and the slot must not be reused until the corresponding backward has consumed it.

---

## 11. What you need to build for your own codebase

For static-shape pipeline training, the minimal graph-aware runtime has these components.

### 11.1 Fixed schedule representation

Represent the local rank’s actual schedule:

```text
warmup events
steady 1F1B events
cooldown events
```

Each event should identify:

```text
kind: forward or backward
microbatch id
layer/block/scope id
input source / output destination
communication dependency, if any
```

### 11.2 Graph slot liveness

A slot owns the static buffers and graph objects for one live activation context.

```python
class GraphSlot:
    fwd_graph: torch.cuda.CUDAGraph
    bwd_graph: torch.cuda.CUDAGraph
    static_fwd_inputs: tuple[torch.Tensor, ...]
    static_fwd_outputs: tuple[torch.Tensor, ...]
    static_bwd_inputs: tuple[torch.Tensor, ...]
    static_bwd_outputs: tuple[torch.Tensor, ...]
    live_microbatch: int | None
```

The central invariant:

```text
free_slots contains only slots whose saved forward context
has already been consumed by backward.
```

A simple scheduler:

```python
free_slots = {layer_id: deque(slots_for_layer)}
live = {}  # (layer_id, mb_id) -> slot

for event in schedule:
    if event.kind == "forward":
        slot = free_slots[event.layer_id].popleft()
        copy_into(slot.static_fwd_inputs, event.real_inputs)
        slot.fwd_graph.replay()
        live[(event.layer_id, event.mb_id)] = slot

    elif event.kind == "backward":
        slot = live.pop((event.layer_id, event.mb_id))
        copy_into(slot.static_bwd_inputs, event.real_grad_outputs)
        slot.bwd_graph.replay()
        free_slots[event.layer_id].append(slot)
```

The easy first implementation allocates one slot per microbatch per captured layer/scope. The optimized version computes the maximum live slot count from the actual schedule and reuses slots when liveness permits.

### 11.3 Static buffers

Each graph slot needs stable input/output surfaces:

```text
static forward inputs
static forward outputs
static backward grad outputs
static backward grad inputs
possibly static loss/target buffers
possibly static recv/send buffers
```

Do not reassign those tensors. Copy new data into them.

```python
slot.static_x.copy_(real_x)  # correct
slot.static_x = real_x       # wrong for captured graph replay
```

### 11.4 Capture phase

For a layer/scope runner, a rough lifecycle is:

```text
1. create static buffers
2. run eager warmup on side stream
3. capture forward graph
4. capture backward graph
5. replay according to schedule
```

If using compiler fusion:

```text
1. wrap module with torch.compile(..., mode="max-autotune-no-cudagraphs")
2. warm up until compilation/autotuning is complete
3. capture the compiled module’s CUDA work
```

### 11.5 Pool policy

Start conservatively:

```text
separate pools:
    easier correctness
    higher memory
```

Then optimize:

```text
shared pool:
    lower memory
    requires fixed capture/replay order
    no concurrent replays
    no live tensor overwritten by later graph
```

You need tests that intentionally stress output/activation lifetimes before enabling aggressive pool sharing.

### 11.6 Autograd integration

There are two common approaches.

#### Approach A: use `make_graphed_callables()` where possible

Pros:

```text
less custom autograd code
automatic fwd/bwd graph wrappers
warmup and some pool handling built in
```

Cons:

```text
still needs schedule/liveness management for PP
less control over advanced runtime behavior
harder to integrate unusual FP8/communication/pipeline policies
```

#### Approach B: custom autograd replay nodes

A Megatron-like runner typically exposes a forward autograd node. Its forward copies inputs into static buffers and replays the forward graph. Its backward copies grad outputs into static buffers and replays the backward graph.

Conceptually:

```python
class GraphedBlockFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, runner, *inputs):
        runner.copy_inputs(inputs)
        runner.fwd_graph.replay()
        ctx.runner = runner
        return runner.static_outputs

    @staticmethod
    def backward(ctx, *grad_outputs):
        runner = ctx.runner
        runner.copy_grad_outputs(grad_outputs)
        runner.bwd_graph.replay()
        return (None, *runner.static_grad_inputs)
```

For pipeline training, this must be paired with graph-slot ownership. A single runner can serve only one live microbatch unless it owns multiple activation slots.

---

## 12. Full-iteration implementation sketch

A full-iteration graph captures the entire local training step, excluding optimizer.

```python
# 1. Compile/fuse without hidden CUDA Graphs.
model = torch.compile(model, mode="max-autotune-no-cudagraphs")

# 2. Allocate persistent static IO buffers.
static_inputs = allocate_microbatch_inputs()
static_targets = allocate_microbatch_targets()
static_recv = allocate_pipeline_recv_buffers()
static_send = allocate_pipeline_send_buffers()

# 3. Warm up the full local 1F1B step.
for _ in range(num_warmup):
    run_local_1f1b_step(
        model,
        static_inputs,
        static_targets,
        static_recv,
        static_send,
    )
    zero_grad_or_reset_static_grads()

# 4. Capture the full step.
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    run_local_1f1b_step(
        model,
        static_inputs,
        static_targets,
        static_recv,
        static_send,
    )

# 5. Replay.
for batch in loader:
    copy_batch_into_static_buffers(batch, static_inputs, static_targets)
    g.replay()
    optimizer_step_outside_graph()
    zero_grad_or_reset_static_grads()
```

This is the cleanest correctness model if everything is capturable. It is also the least forgiving. Any CPU sync, dynamic branch, dynamic shape, changing communication order, or Python-side state mutation inside the captured step can break correctness or captureability.

---

## 13. Layer-wise implementation sketch

Layer-wise graphing is more incremental.

```python
class LayerExecutor:
    def __init__(self, layer, mode, num_slots):
        self.layer = layer
        self.compiled = None
        self.slots = None

        if mode in {"compiled", "cudagraph"}:
            self.compiled = torch.compile(
                layer,
                mode="max-autotune-no-cudagraphs",
            )

        if mode == "cudagraph":
            self.slots = [
                build_graph_slot(self.compiled, sample_args_for_slot(i))
                for i in range(num_slots)
            ]
            self.free = deque(self.slots)
            self.live = {}

    def forward(self, mb_id, *inputs):
        if self.slots is None:
            return self.compiled(*inputs)

        slot = self.free.popleft()
        slot.copy_inputs(inputs)
        slot.fwd_graph.replay()
        self.live[mb_id] = slot
        return slot.static_outputs

    def backward(self, mb_id, *grad_outputs):
        slot = self.live.pop(mb_id)
        slot.copy_grad_outputs(grad_outputs)
        slot.bwd_graph.replay()
        self.free.append(slot)
        return slot.static_grad_inputs
```

The module author can often write a normal `nn.Module`. The graph-specific behavior lives in the executor/runtime. You do not want two full versions of every module; you want one module and multiple execution modes.

---

## 14. Why graph support feels intrusive

For inference or simple training, CUDA Graphs can look like a wrapper:

```python
graphed_model = torch.cuda.make_graphed_callables(model, sample_args)
```

For pipeline training, the graph system touches runtime architecture:

```text
scheduler
activation lifetime
static IO buffers
forward/backward boundaries
memory pool policy
communication ordering
RNG/dropout state
FP8 scale/cache state
grad accumulation semantics
optimizer boundary
```

The module itself can stay mostly unchanged if it is graph-friendly. The execution runtime, however, must be graph-aware.

This is the same reason Megatron’s support is integrated into its training engine. Megatron’s stock training schedule drives warmup, capture, and replay; graphable modules own graph managers; and users select graph mode with config flags rather than manually wiring static buffers into each module.

---

## 15. FP8/MXFP8 weight caches and CUDA Graphs

FP8 training adds another state-lifetime problem. FP8 systems often cache quantized weights and transposes across gradient-accumulation microbatches because weights are unchanged until the optimizer step. In graph mode, those cached buffers must have stable addresses and must be updated/invalidated at the right time.

A typical policy is:

```text
first microbatch after optimizer step:
    quantize/update cached FP8 weight forms

later microbatches in same batch:
    reuse cached FP8 weight forms

optimizer step:
    weights changed; cache must be refreshed next iteration
```

Megatron’s paper mentions a GPU `is_first_microbatch` flag to control microbatch-specific graph behavior such as quantization that runs only on the first microbatch.

For MXFP8 specifically, rowwise and columnwise cached weight forms may both be needed. If you keep both persistently, memory can be roughly comparable to one BF16 compute-weight copy:

```text
rowwise MXFP8 data:     ~1 byte / parameter
columnwise MXFP8 data:  ~1 byte / parameter
scales/padding/layout:  additional overhead
```

So cached MXFP8 weights are mainly a compute-throughput and repeated-cast avoidance feature; they are not automatically a model-weight-memory win versus exactly one BF16 compute copy.

---

## 16. Common failure modes

### 16.1 Reassigning static inputs

Wrong:

```python
static_x = real_x
```

Right:

```python
static_x.copy_(real_x)
```

### 16.2 Reusing a graph slot too early

Wrong:

```text
F(mb0) uses slot A
F(mb1) reuses slot A
B(mb0) reads slot A
```

Right:

```text
F(mb0) uses slot A
B(mb0) consumes slot A
F(mb2) may reuse slot A
```

### 16.3 Sharing graph pools without replay-order discipline

Wrong:

```text
capture order: graph1 -> graph2
replay order:  graph2 -> graph1
```

Right:

```text
capture order == replay order
```

### 16.4 Hidden CPU syncs inside capture

Common culprits:

```text
.item()
print(tensor)
NaN checks that read GPU data on CPU
shape decisions based on GPU values
some debugging/profiling hooks
```

### 16.5 Python-side state mutations expected during replay

During replay, Python code inside the captured region is not executed again. If correctness depends on Python-side counters, list appends, state mutations, or hooks firing every replay, the graph will be wrong unless those effects are moved outside the graph or represented as GPU-visible state.

### 16.6 Dynamic shapes or dynamic launch topology

CUDA Graph replay expects the same kernels with the same arguments/dependencies. Static shapes are the easy case. Dynamic MoE routing is hard because expert token counts affect shapes and launch decisions. Partial graphing leaves dynamic regions eager; full graphing requires making the dynamic path graph-safe with static upper bounds or GPU-side shape handling.

---

## 17. Recommended build sequence

### Phase 1: get compiler fusion without CUDA Graph complexity

```python
model_or_layer = torch.compile(
    model_or_layer,
    mode="max-autotune-no-cudagraphs",
)
```

Verify correctness and performance. This keeps Inductor/Triton benefits while avoiding hidden CUDA Graph lifetimes.

### Phase 2: graph a small non-pipeline scope

Use either manual `torch.cuda.CUDAGraph` or `make_graphed_callables()` on a simple layer/block with static inputs. Confirm:

```text
forward correctness
backward correctness
grad accumulation correctness
memory reserved vs allocated
no output overwrite bugs
```

### Phase 3: add graph slots

Implement:

```text
free slot list
live slot map
slot reuse after backward only
static input/output/grad buffers
```

Start with one slot per microbatch. Optimize slot count later.

### Phase 4: integrate with 1F1B schedule

Drive graph replay from the same schedule that drives eager execution:

```text
warmup
steady 1F1B
cooldown
```

Record or generate the exact order, then capture/replay in that order.

### Phase 5: memory-pool optimization

Start with separate pools. Move to shared pools only after correctness is stable. Shared pools require fixed capture/replay order and no concurrent replay.

### Phase 6: full-iteration graphing, if needed

Once layer-wise graphing is correct, decide if full-iteration graphing is worth the stricter constraints. It can remove more CPU overhead, but debugging becomes more global.

---

## 18. Design choice matrix

| Design | Good for | Main benefit | Main cost |
|---|---|---|---|
| `torch.compile(..., reduce-overhead)` | Simple non-PP workloads | Easy automatic CUDA Graphs | Hidden lifetime behavior; not PP-aware |
| `torch.compile(..., max-autotune-no-cudagraphs)` | Any custom runtime | Fusion/autotune without hidden CUDA Graphs | Does not remove launch overhead by itself |
| `make_graphed_callables()` | Simple static modules with autograd | Drop-in fwd/bwd graph wrapper | Still needs scheduler liveness for PP |
| Manual per-layer graph manager | PP/1F1B, custom training runtime | Fine control, incremental adoption | Requires slots, buffers, capture order, autograd integration |
| Full-iteration graph | Fully static/capturable local step | Maximum CPU overhead reduction | Strict constraints, harder debugging |

---

## 19. Core invariants to enforce in code

```text
1. A replayed graph must use the same pointer addresses captured originally.

2. New data enters a graph through copy_ into static buffers,
   not tensor reassignment.

3. A graph slot with saved forward context is live until its backward graph
   has consumed that context.

4. Shared-pool graphs must replay in capture order and never concurrently.

5. Python side effects inside capture do not happen on replay.

6. torch.compile fusion and CUDA Graph replay should be treated as separate
   layers; avoid hidden automatic CUDA Graphs when building a manual graph manager.

7. Full-iteration graphs preserve logical lifetimes through captured order;
   they make addresses persistent, not every activation value permanently live.
```

---

## 20. Practical recommendation

For your codebase, given static shapes and pipeline-style training, I would not start with automatic CUDA Graphs from `torch.compile`.

Start with:

```python
compiled = torch.compile(module, mode="max-autotune-no-cudagraphs")
```

Then build one of:

```text
A. full local training-step graph
   if the entire local 1F1B step is capturable

B. per-layer/per-scope graph manager
   if you need incremental rollout, dynamic exceptions, or easier debugging
```

For 1F1B, the essential system is not complicated conceptually, but it must exist:

```text
schedule events
microbatch graph slots
static buffers
fwd/bwd graph capture
slot liveness
memory-pool policy
```

Once those invariants are explicit, CUDA Graphs become much less mysterious. They are just fixed-address replay of GPU work; the hard part is making your training runtime honest about which addresses are live and when they may be reused.

---

## Sources

- PyTorch CUDA semantics: CUDA Graph replay, fixed pointer arguments, `cudaGraphLaunch`, static input/output references, and graph-private pools: https://docs.pytorch.org/docs/2.12/notes/cuda.html
- PyTorch `torch.compile` modes, including `reduce-overhead`, `max-autotune`, and `max-autotune-no-cudagraphs`: https://docs.pytorch.org/docs/2.12/generated/torch.compile.html
- PyTorch `torch.cuda.make_graphed_callables()`: https://docs.pytorch.org/docs/2.12/generated/torch.cuda.make_graphed_callables.html
- PyTorch CUDAGraph Trees: fixed addresses, allocator behavior on replay, and shared-pool constraints: https://docs.pytorch.org/docs/2.12/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html
- NVIDIA CUDA Graph Best Practices for PyTorch: memory-pool isolation and sharing: https://docs.nvidia.com/dl-cuda-graph/troubleshooting/memory-issues.html
- NVIDIA Transformer Engine and Megatron-LM CUDA Graph support: https://docs.nvidia.com/dl-cuda-graph/torch-cuda-graph/te-megatron-cuda-graphs.html
- Megatron-LM CUDA Graph user guide: https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/cuda_graph.md
- Megatron-Core MoE paper, “Scalable Training of Mixture-of-Experts Models with Megatron Core,” arXiv:2603.07685: https://arxiv.org/abs/2603.07685
