# FP8-Only MoE Expert Params Plan

Date: 2026-05-08

## Goal

The current rowwise FP8 MoE path keeps three resident expert-weight copies:

```text
fp32 optimizer main param
  -> bf16 model param
  -> MXFP8 forward RHS cache
  -> MXFP8 transposed RHS cache for dgrad
```

The target path is:

```text
fp32 optimizer main param
  -> MXFP8 forward RHS model store
  -> MXFP8 transposed RHS model store for dgrad
```

All non-expert parameters should remain on the normal bf16 model-param path.
The expert optimizer state and update math should remain high precision. The
quality target is bitwise or numerically equivalent behavior to the current
`bf16 weight + FP8 cache` code, modulo the existing quantization step from fp32
main params into the two MXFP8 weight orientations.

The practical memory target is to remove the resident bf16 routed/shared expert
model params. Two MXFP8 orientations are roughly bf16-size:

```text
bf16 weight                 ~= 2.000 bytes / element
MXFP8 q + e8m0 scales        ~= 1.031 bytes / element
two MXFP8 orientations       ~= 2.062 bytes / element, plus padding/alignment
```

This is a major plumbing refactor. It touches module parameter registration,
autograd weight-gradient delivery, DDP bucket/reduction, optimizer main-param
sync, checkpointing, and initialization.

## Non-Goals

- Do not change the numerical recipe for expert updates.
- Do not make expert weight gradients FP8. Expert accumulated gradients should
  stay bf16 at the logical model-param boundary, with the existing option to
  upcast/reduce/clip/update in fp32 inside the optimizer.
- Do not implement a native MXFP8 Wgrad kernel as part of this refactor.
  Wgrad can keep the current BF16 grouped-mm fallback.
- Do not make FP8-only params the default until a multi-step training smoke test
  matches the current path.
- Do not remove the existing bf16-param FP8-cache path. Keep it as the reference
  and fallback.

## Current State

Routed experts:

- `RoutedExperts.w_up_gate` and `RoutedExperts.w_down` are real trainable
  `nn.Parameter`s.
- In rowwise FP8 mode, `refresh_rowwise_fp8_cache()` quantizes each weight into
  two RHS caches:
  - forward orientation
  - transposed orientation for dgrad
- `scaled_grouped_mm_q()` receives the bf16 parameter as `mat_b`, plus optional
  `prequantized_rhs` and `prequantized_rhs_for_dgrad`.

Shared experts:

- `SharedExperts.w_up_gate` and `SharedExperts.w_down` are also real trainable
  `nn.Parameter`s.
- Shared FP8 helpers in `fp8.py` use the same two-orientation cache pattern.

Kernel wrapper:

- Forward uses `aten::_scaled_grouped_mm_v2`.
- Dgrad uses another forward-shaped MXFP8 grouped-mm with the transposed RHS
  cache.
- Wgrad falls back to BF16 `F.grouped_mm`.
- The returned `grad_b` currently belongs to the real bf16 model parameter.

Optimizer/DDP:

- The model is broadly cast to bf16 in `MoEFusedV2Transformer.init_weights()`
  and `MoEFusedV2Transformer.apply_dp()`.
- `MultiGroupDistributedDataParallel` assumes every trainable model parameter
  has a normal bucket-view gradient, or an fp32 accumulation bucket view.
- `MoEFusedV2Optimizer` maintains fp32 main params when the model params are
  bf16, then copies main params back into model params and refreshes FP8 caches.
- Flat model sync groups assume a real contiguous model parameter storage.

## Core Design

Introduce a logical expert parameter abstraction. It should represent one expert
weight to the optimizer and checkpoint code, while representing two MXFP8
physical model stores to the forward/backward kernels.

Suggested structure:

```python
class MXFP8ExpertWeight:
    logical_name: str
    logical_shape: torch.Size
    owner: nn.Module

    # Forward RHS orientation used by scaled grouped-mm forward.
    rhs_q: torch.Tensor
    rhs_scales: torch.Tensor
    rhs_shape: tuple[int, int, int]

    # Transposed RHS orientation used by scaled grouped-mm dgrad.
    rhs_t_q: torch.Tensor
    rhs_t_scales: torch.Tensor
    rhs_t_shape: tuple[int, int, int]

    # Logical high-precision gradient accumulator for the weight.
    grad_bf16: Optional[torch.Tensor]
    main_grad_fp32: Optional[torch.Tensor]

    # Optional fake Parameter if needed for existing traversal hooks.
    fake_param: Optional[nn.Parameter]
```

The abstraction should provide:

- `quantize_from_main(main_full_or_local)`: refresh both MXFP8 orientations.
- `zero_grad(set_to_none=True)`: clear logical grad buffers.
- `accumulate_wgrad(grad_b)`: accumulate BF16 logical Wgrad.
- `named_logical_parameters()`: expose logical trainable entries to the
  optimizer without requiring bf16 resident storage.
- `state_dict` helpers for loading/saving from the fp32 main param path.

The first implementation can be explicit and hacky. It does not need to look
like a normal `nn.Parameter` as long as the optimizer, DDP wrapper, checkpoint
code, and training module understand it.

## Why Not Raw FP8 Parameters

Using `nn.Parameter(torch.empty(..., dtype=torch.float8_e4m3fn))` is not enough.
PyTorch autograd will accumulate `.grad` with the parameter dtype. A custom
autograd function returning BF16 grad to a float8 leaf still produces a float8
`.grad`. That violates the requirement that expert accumulated grads remain
bf16/high precision.

Raw FP8 parameters also cannot represent the required scale tensors. The useful
model representation is not one `torch.float8_*` tensor. It is qdata plus e8m0
scales, in two orientations.

## Autograd Plan

Add an FP8-only version of the scaled grouped-mm autograd path.

Current logical API:

```python
scaled_grouped_mm_q(mat_a, mat_b, prequantized_rhs=..., prequantized_rhs_for_dgrad=...)
```

Target logical API:

```python
scaled_grouped_mm_q_fp8_weight(
    mat_a,
    weight_store,
    *,
    offs,
    input_grad_out=None,
    prequantized_lhs=None,
)
```

Forward:

- Use `weight_store.rhs_q` and `weight_store.rhs_scales`.
- Do not require a bf16 `mat_b`.
- Save the minimum metadata needed for backward:
  - logical shapes
  - `offs`
  - `weight_store` or an opaque handle
  - LHS q/scales or bf16 LHS as today, depending on Wgrad fallback needs

Dgrad:

- Use `weight_store.rhs_t_q` and `weight_store.rhs_t_scales`.
- Preserve the current MXFP8 dgrad behavior.
- Continue to consume `OlmoMXFP8Tensor` gradients as prequantized LHS when
  available.

Wgrad:

- Compute BF16 Wgrad with the same fallback math as today:

```text
grad_b = grouped_mm(grad_out_bf16.T, mat_a_bf16).T
```

- Instead of returning `grad_b` as autograd grad for an FP8 parameter, call
  `weight_store.accumulate_wgrad(grad_b)`.
- Return no gradient for the weight-store input because it is not a tensor leaf.

Implementation options:

1. Make `weight_store` a non-tensor argument on a custom autograd function.
   This is the most direct eager/autograd path.
2. Pass explicit q/scales tensors plus a `grad_sink` object. This is easier to
   make compiler-legible later, but more invasive in signatures.
3. Use a fake bf16 `nn.Parameter` with empty or scalar storage, and redirect
   its gradient in a post-accumulate hook. This is the hackiest but may reduce
   DDP traversal changes. It must not allocate the full bf16 expert storage.

Preferred first stage: option 1 for routed experts in eager islands. The current
FP8 path already uses graph breaks around the hard parts, so keeping this path
opaque is acceptable for the first milestone.

## Gradient Accumulation Contract

Expert logical wgrad should be BF16 at the model boundary.

Cases:

- `accumulate_grads_in_fp32=False`: `weight_store.grad_bf16` is the authoritative
  logical model grad.
- `accumulate_grads_in_fp32=True`: the grouped-mm Wgrad can first accumulate into
  BF16, then a DDP/optimizer hook upcasts into the existing fp32 grad bucket, or
  it can accumulate directly into `weight_store.main_grad_fp32` if that gives
  cleaner bucket ownership.

The important rule is that no expert weight gradient is accumulated into FP8
storage. FP8 is only the resident model-weight representation used by kernels.

## DDP Plan

`MultiGroupDistributedDataParallel` currently discovers normal parameters and
builds bucket views from them. FP8-only expert weights need a parallel logical
parameter registry.

Add a module protocol:

```python
def named_logical_parameters(self) -> Iterator[tuple[str, LogicalParam]]:
    ...
```

or, more narrowly:

```python
def named_mxfp8_expert_weights(self) -> Iterator[tuple[str, MXFP8ExpertWeight]]:
    ...
```

DDP changes:

- Keep normal parameters in existing buckets.
- Add logical expert weights to DDP process-group mapping.
- Build grad buckets for logical expert weights using logical shape and grad
  dtype, not physical FP8 qdata dtype.
- Process group selection should mirror current expert-param behavior:
  - routed expert logical weights use `ep_dp`
  - dense/non-expert params use `dp`
  - shared expert weights need the same group currently used for their params
- Finalize missing expert grads by zeroing the logical bucket view, same as
  missing normal grads today.

Two implementation routes:

1. Integrate logical weights into `MultiGroupDistributedDataParallel`.
   This is cleaner long term.
2. Leave DDP for real params only, and let `MoEFusedV2Optimizer` reduce-scatter
   logical expert grads from the weight stores.
   This is less invasive to DDP, but duplicates reduction scheduling and overlap
   logic.

Preferred staging:

- Stage 1 uses optimizer-owned reduction for logical expert grads.
- Stage 2 moves logical expert grads into DDP buckets if overlap becomes
  important or if code duplication gets too ugly.

## Optimizer Plan

`MoEFusedV2Optimizer` should treat FP8-only expert weights as logical params
with fp32 main params.

Required changes:

- Extend param group construction to include logical expert weights.
- Store `states[f"{name}.main"]` exactly as today, in fp32 DTensor form.
- Store moments exactly as today.
- Store logical shape and physical weight-store reference in each optimizer
  entry.
- During optimizer init, initialize main params from model initialization, not
  from bf16 model param data.
- During `_copy_main_params_to_model_params()`, route expert logical weights to
  `weight_store.quantize_from_main(...)` instead of `param.data.copy_(...)`.
- Flat model sync groups need a parallel code path because there is no bf16
  flat model buffer for FP8-only expert weights.

Refresh/sync cases:

- Replicated logical param:
  - read local fp32 main
  - reshape to logical shape
  - quantize both orientations
- Sharded logical param:
  - all-gather fp32 main shards across the owning process group
  - reshape full logical tensor
  - quantize both orientations
  - free temporary full bf16/fp32 staging tensor as soon as possible

The gather output should be quantized directly into `rhs_q/scales` and
`rhs_t_q/scales`. A temporary bf16 or fp32 full weight is acceptable in the
first implementation, but should be scoped tightly inside the refresh call.

Optimizer grad collection:

- Normal params use existing `_reduce_scatter_model_grads()` or
  `_copy_model_grads_to_main_grads()`.
- Logical FP8 expert weights use `weight_store.grad_bf16` or
  `weight_store.main_grad_fp32`.
- Reduce-scatter/all-reduce behavior should match the existing param group
  process-group semantics.
- Divide by global DP world size exactly as current expert grad code does.
- Clip grads together with normal params after they are represented as
  `main_grad` entries.

## Initialization Plan

Current initialization materializes bf16 params, calls reset/init methods, then
the optimizer copies bf16 into fp32 main.

Target flow:

1. Build model with either:
   - normal bf16 expert params when `fp8_only_params=False`
   - FP8 expert weight stores plus temporary init buffers when
     `fp8_only_params=True`
2. During `init_moe_v2`, initialize expert weights into a temporary high
   precision tensor.
3. Copy that tensor into fp32 optimizer main state when optimizer is built.
4. Quantize it into both FP8 model orientations.
5. Immediately drop the temporary high-precision init tensor.

Open question:

- The optimizer is currently built after model initialization. If optimizer main
  state is not available during init, the model can temporarily hold fp32 init
  tensors in the weight store and hand them to the optimizer, then clear them.
  This is acceptable for init-time peak memory.

## Module Casting Plan

Broad calls like `self.to(torch.bfloat16)` must not rewrite FP8 expert stores.

Required changes:

- Replace broad casts with a model method that casts only normal floating
  parameters and buffers.
- Skip `MXFP8ExpertWeight` q/scales stores.
- Keep qdata `float8_e4m3fn` and scales `float8_e8m0fnu`.
- Ensure `to_empty(device=...)` or meta-device flows allocate q/scales correctly.

This is a likely source of silent bugs, so add explicit assertions after model
init and after DDP wrapping:

```text
normal params: expected bf16
expert FP8 stores: q=float8_e4m3fn, scales=float8_e8m0fnu
no full-size bf16 expert param storage
```

## Checkpointing Plan

Checkpoint the fp32 main params and optimizer states as the authoritative expert
state. Do not require saving FP8 model q/scales.

Load behavior:

- Load fp32 main params.
- Recreate FP8 expert stores from main params after load.
- If loading an old checkpoint with bf16 expert model params but no logical
  FP8-only metadata, map those weights into the new logical main-param entries.

Save behavior:

- Keep existing `.main` keys where possible.
- Avoid adding q/scales to durable training checkpoints unless explicitly
  requested for debugging.
- Make conversion/HF export read from fp32 main or regenerate bf16 weights on
  demand.

Compatibility goal:

- Current checkpoints should load into both paths.
- FP8-only checkpoints should be resumable without the old bf16 model params.

## State Dict And Parameter Naming

Keep logical names identical to current expert parameter names where possible:

```text
blocks.N.routed_experts.w_up_gate
blocks.N.routed_experts.w_down
blocks.N.shared_experts.w_up_gate
blocks.N.shared_experts.w_down
```

Optimizer state keys should continue to look like:

```text
module.blocks.N.routed_experts.w_up_gate.main
module.blocks.N.routed_experts.w_up_gate.exp_avg
module.blocks.N.routed_experts.w_up_gate.exp_avg_sq
```

The model state dict can either:

1. Hide physical q/scales and expose logical high-precision weights only when
   explicitly materialized.
2. Expose q/scales under implementation keys and rely on optimizer checkpoint
   for training resume.

Preferred:

- Training checkpoints: optimizer `.main` is authoritative.
- Model-only export: materialize high-precision expert weights on demand.
- Debug option: save q/scales under private keys.

## Staged Implementation

### Stage 0: Instrument Current Memory And Equivalence

Add diagnostics before changing behavior:

- Count resident expert bf16 params.
- Count FP8 q/scales cache bytes by orientation.
- Count optimizer main/moment bytes.
- Print per-block or aggregate memory in rank 0 logs.

Add tests around current behavior:

- Confirm two FP8 orientations exist per expert weight.
- Confirm current FP8 output and gradients match the existing baseline.
- Confirm Wgrad dtype is bf16 or fp32 according to grad accumulation config.

Exit criteria:

- A short current-path training run logs expected memory and passes existing
  rowwise FP8 tests.

### Stage 1: Create MXFP8ExpertWeight Without Removing BF16 Params

Add the abstraction and populate it from existing bf16 params.

- `RoutedExperts` and shared expert blocks still keep normal bf16 params.
- `MXFP8ExpertWeight` mirrors the current cache fields.
- Forward can be switched to read from the new store but still passes bf16
  `mat_b` to the old autograd function.

Exit criteria:

- No behavior change.
- Existing tests pass.
- Memory unchanged except for negligible object metadata.

### Stage 2: Add FP8-Weight Autograd Function With BF16 Param Still Present

Implement the new grouped-mm autograd path that reads q/scales from the store
and accumulates BF16 Wgrad into the store.

- Keep bf16 params allocated as a reference.
- In test mode, compare:
  - old `param.grad`
  - new `weight_store.grad_bf16`
- Forward and dgrad should use the same q/scales as the current path.
- Wgrad should be numerically identical to current fallback.

Exit criteria:

- Unit test for routed expert forward/backward where old and new Wgrad match.
- One debug training step can run with dual path enabled and assert close grads.

### Stage 3: Optimizer Reads Logical Expert Grads

Teach `MoEFusedV2Optimizer` to collect logical expert grads from the store.

- Keep bf16 params present, but mark expert params ignored for optimizer in the
  experimental path.
- Add logical expert entries to optimizer groups.
- Reduce, average, clip, and update fp32 main params exactly as for normal
  params.
- After step, quantize main params into `MXFP8ExpertWeight`.
- Optionally still refresh the old cache from bf16 params for comparison.

Exit criteria:

- One optimizer step updates logical main params.
- Wgrad and update direction match the old path within tolerance.
- Current checkpoint save/load still works in non-FP8-only mode.

### Stage 4: Remove BF16 Expert Param From Forward Path

Allocate routed expert modules without full bf16 expert `nn.Parameter` storage
when `fp8_only_params=True`.

Options:

- Do not register expert weights as parameters at all. Use logical registry.
- Register scalar-storage fake parameters only if required by traversal, hooks,
  or checkpoint code.
- Register meta/empty fake parameters only if all consumers are hardened against
  them.

Requirements:

- No full-size bf16 expert param storage after DDP wrapping.
- No autograd gradient accumulation into FP8 qdata tensors.
- Logical expert grads still bf16.

Exit criteria:

- Unit test confirms no full-size bf16 expert params exist.
- Forward/backward works for one routed expert layer.
- Optimizer step refreshes q/scales from fp32 main.

### Stage 5: DDP And Distributed Grad Reduction

Make distributed training robust.

Initial route:

- Let optimizer reduce logical expert grads.
- Keep DDP responsible for normal params.
- Explicitly zero or clear logical grads in the training module's zero-grad
  path.

Later route:

- Add logical expert weights to `MultiGroupDistributedDataParallel` buckets if
  overlap is needed.

Exit criteria:

- 1 node, EP > 1, DP/EP_DP reduction produces matching grads across equivalent
  ranks.
- Missing expert grads are correctly zeroed for experts with no tokens.
- `no_sync` and gradient accumulation preserve logical expert grads.

### Stage 6: Shared Experts

After routed experts are stable, convert shared experts.

Shared experts are simpler in some ways because they are not EP-sharded like
routed experts, but they use both regular matmul-shaped up/gate and grouped
down paths in the helper code.

Required:

- FP8-only store for shared `w_up_gate`.
- FP8-only store for shared `w_down`.
- Logical grad accumulation for both.
- Correct DP process group assignment.

Exit criteria:

- Shared expert rowwise FP8 tests pass.
- NUM_SHARED_EXPERTS=1 and NUM_SHARED_EXPERTS>1 both work.

### Stage 7: Checkpoint And Resume

Add checkpoint compatibility tests.

Test matrix:

- old checkpoint -> old path
- old checkpoint -> FP8-only path
- FP8-only checkpoint -> FP8-only path
- FP8-only checkpoint -> export/materialize bf16 model weights

Exit criteria:

- Resume after one step gives same next loss as uninterrupted run, within
  expected nondeterminism.

### Stage 8: Memory And Throughput Validation

Compare:

```text
bf16 experts only
current bf16 experts + FP8 caches
new FP8-only experts
```

Measure:

- resident model-param bytes
- q/scales bytes
- optimizer state bytes
- activation buffer bytes
- peak memory before forward, after forward, after backward, after optimizer
- step time and major kernel timings

Exit criteria:

- Expert resident model-weight memory drops by about the bf16 expert-param size.
- Quality and loss match current rowwise FP8 path in a short run.
- Throughput regression is acceptable.

## Verification Plan

Unit tests:

- `MXFP8ExpertWeight` quantizes both orientations with expected shapes/dtypes.
- FP8-only grouped-mm forward matches current cache path.
- Dgrad matches current cache path.
- Wgrad sink matches current `param.grad`.
- Logical zero-grad works with accumulation over multiple microbatches.
- Missing expert grads become zero.
- Broad model cast does not corrupt q/scales.

Distributed tests:

- 1 GPU eager sanity.
- 4 GPU EP no-sync rowwise FP8 no-TBO.
- DP > 1 without EP.
- EP_MP > 1 and EP_DP > 1.
- Grad accumulation with `no_sync`.
- Eval-only path.

Training smoke:

```bash
torchrun --nproc-per-node 4 \
  src/scripts/train/OLMoE3-dev-260429-m001-dbg.py \
  train OLMoE3-dev-260429-m001-dbg localhost \
  model.block.rowwise_fp8.enabled=true \
  model.block.rowwise_fp8.fp8_only_params=true \
  trainer.max_duration.value=1 \
  trainer.max_duration.unit=steps \
  trainer.no_checkpoints=true \
  trainer.callbacks.checkpointer.enabled=false
```

Then run a longer smoke:

- 10 to 50 steps.
- Compare loss curve, grad norm, and step skipped metric against current FP8
  path using the same seed.

## Debug Knobs

Add environment/config switches:

```text
rowwise_fp8.fp8_only_params=false
OLMO_MOE_FP8_ONLY_PARAMS=0|1
OLMO_MOE_FP8_ONLY_COMPARE_BF16_PARAM=0|1
OLMO_MOE_FP8_ONLY_SAVE_DEBUG_QSCALES=0|1
OLMO_MOE_FP8_ONLY_FORCE_OPTIM_REDUCE=0|1
```

Useful debug mode:

- Keep bf16 expert params allocated.
- Run FP8-only autograd path.
- Compare logical store Wgrad against bf16 `param.grad`.
- Abort on mismatch.

This lets us validate the hard autograd/optimizer changes before taking the
memory win.

## Main Risks

Autograd:

- Accidentally accumulating FP8 grads into raw qdata or fake FP8 params.
- Losing Wgrad for no-token or checkpointed paths.
- Tensor-subclass gradients and compiler graph breaks becoming harder to reason
  about.

DDP:

- Bucket-view assumptions break for logical params.
- `no_sync` semantics diverge between normal params and logical expert params.
- Missing grads are not zeroed consistently.

Optimizer:

- Main-param to FP8-store sync accidentally materializes long-lived bf16 copies.
- Sharded main-param all-gather writes q/scales with wrong expert shard order.
- Grad averaging across DP, EP_DP, and EP_MP diverges from current semantics.

Checkpoint:

- Old checkpoint compatibility can silently map the wrong names.
- Model-only state dict consumers may expect real expert `nn.Parameter`s.

Compile:

- The first implementation should stay behind eager islands. Compiler-native
  support can come after correctness and memory are proven.

## Recommended First Milestone

Do not remove bf16 storage first. First make the new logical path produce the
same forward, dgrad, Wgrad, and optimizer update while the old bf16 params are
still available for comparison.

First PR-sized target:

1. Add `MXFP8ExpertWeight`.
2. Add routed expert dual-path debug mode.
3. Add `scaled_grouped_mm_q_fp8_weight()` that writes BF16 Wgrad to the store.
4. Compare store Wgrad to existing bf16 `param.grad`.
5. Run current rowwise FP8 tests plus one debug train step.

Only after that should we delete or avoid allocating the bf16 expert model
storage.

## Implementation Progress

2026-05-08 first slice:

- Added `MXFP8ExpertWeight`, a transitional logical expert-weight store that
  owns forward and transposed MXFP8 RHS caches while the existing bf16
  `nn.Parameter` remains the gradient/optimizer anchor.
- Added `scaled_grouped_mm_q_fp8_weight()`, a cached-RHS autograd wrapper.
  Forward and dgrad consume the MXFP8 caches directly; Wgrad is still returned
  to a normal high-precision `grad_anchor` tensor so existing DDP/optimizer
  plumbing keeps working.
- Routed experts now refresh the `MXFP8ExpertWeight` stores and use
  `scaled_grouped_mm_q_fp8_weight()` in the rowwise FP8 path.
- This is not FP8-only storage yet. The bf16 expert params are still allocated
  and still receive gradients. This is intentional: it gives us a safe bridge
  before changing DDP, optimizer ownership, checkpointing, and fake/logical
  parameter traversal.

2026-05-09 second slice:

- Extended `scaled_grouped_mm_q_fp8_weight()` with an optional `wgrad_sink`.
  The wrapper now computes Wgrad once, returns it to the existing bf16 anchor
  parameter, and can also accumulate the same BF16 Wgrad into
  `MXFP8ExpertWeight.grad_bf16`.
- Routed experts enable the side-channel Wgrad sink only when
  `rowwise_fp8.fp8_only_params=True`. This keeps the default rowwise FP8 path
  from allocating duplicate store-side gradients.
- The up/gate projection uses `wgrad_sink_transpose_last2=True`, because the
  anchor passed to grouped-mm is the forward RHS view `[E, D, 2H]` while the
  logical expert parameter shape remains `[E, 2H, D]`.
- CUDA parity smoke on a B200 confirmed that store-side BF16 Wgrads exactly
  match the current bf16 anchor parameter grads for routed `w_up_gate` and
  `w_down`.

2026-05-09 third slice:

- Split FP8 cache invalidation from logical grad clearing. `MXFP8ExpertWeight`
  now keeps `grad_bf16` across cache invalidation and clears it only through
  `zero_grad()`.
- Added `named_mxfp8_expert_weights()` and zero/main-grad helpers on routed
  experts, MoE blocks, and the MoE model. `MultiGroupDistributedDataParallel`
  now calls the logical zero hook in both bucket-preserving and set-to-none
  zero-grad paths.
- Added a post-reduction bridge:
  `sync_mxfp8_expert_weight_grads_from_anchor()`. In the transitional path,
  after DDP finalizes reduced anchor grads, the logical FP8 stores can mirror
  those reduced grads back into `grad_bf16`.
- Added `refresh_from_logical_weight()` on `MXFP8ExpertWeight`, so the next
  optimizer stage has one call that turns a logical high-precision weight into
  the forward and dgrad MXFP8 orientations.
- Verified a two-iteration CUDA lifecycle smoke: store grads match anchor grads
  exactly, `zero_grad(set_to_none=False)` zeros both, and the next backward
  produces fresh store grads.
- Next implementation boundary: replace optimizer param-group entries for
  `fp8_only_params=True` so `MoEFusedV2Optimizer` consumes
  `MXFP8ExpertWeight.grad_bf16` and quantizes fp32 main params directly back
  into the two MXFP8 stores. The bf16 anchors should remain allocated for
  comparison until that update path has parity.

2026-05-09 fourth slice:

- Added a tensor-like optimizer adapter surface to `MXFP8ExpertWeight`
  (`shape`, `ndim`, `numel`, `dtype`, `device`, `type()`, `data`, and grad
  aliases). In this transitional stage, `data` still points at the bf16 anchor
  parameter so optimizer main params can initialize from the current model
  weights.
- `MoEFusedV2OptimizerConfig.build_groups()` now skips routed expert bf16
  anchor params when their owner is in `rowwise_fp8.fp8_only_params=True`, and
  inserts the matching `MXFP8ExpertWeight` under the original parameter names.
  Shared expert anchors are intentionally not skipped yet because shared
  logical FP8 stores have not been implemented.
- `MoEFusedV2Optimizer` can now allocate fp32 main/moment state for logical
  MXFP8 expert weights, read `grad_bf16` as the model-boundary grad, and copy
  updated fp32 main params back into both MXFP8 orientations through
  `refresh_from_logical_weight()`. While anchors still exist, the copy-back path
  also updates the anchor data for parity/debugging.
- Flat bf16 model-param sync groups skip logical MXFP8 weights. Logical weights
  use their own direct main-param-to-MXFP8 refresh path after optimizer updates.
- A single-rank CUDA optimizer-step smoke now passes with only logical routed
  expert weights in the optimizer group: store BF16 grads are consumed, fp32
  main params update, anchors are copied for comparison, and both MXFP8 cache
  orientations refresh.
- Fixed an optimizer grad-norm edge case where empty replicated/sharded grad
  lists produce a CPU scalar that cannot be all-reduced on an NCCL group.
- Remaining checkpoint before declaring Stage 3 done: run an end-to-end train
  smoke where routed expert anchors are excluded from optimizer groups, logical
  stores own the optimizer state, and one or more real training steps match the
  current bf16-anchor FP8-cache path within tolerance.

2026-05-09 fifth slice:

- Routed expert bf16 anchors now stop participating in autograd when
  `rowwise_fp8.enabled=True` and `fp8_only_params=True`.
  `_sync_rowwise_fp8_weight_anchors()` sets `requires_grad_(False)`, and
  `apply_dp()` calls `disable_mxfp8_expert_anchor_grads()` before
  `MultiGroupDistributedDataParallel` builds gradient buckets. DDP still sees
  the anchors for initialization/broadcast sync, but it no longer allocates
  grad buckets for routed `w_up_gate` / `w_down`.
- The rowwise FP8 forward now passes detached bf16 anchors into
  `scaled_grouped_mm_q_fp8_weight()` in fp8-only mode. Wgrad is still computed
  by the custom autograd wrapper, but it accumulates only into
  `MXFP8ExpertWeight.grad_bf16`.
- Because logical MXFP8 Wgrads are no longer reduced by DDP buckets, the
  non-reduce-scatter optimizer path now explicitly all-reduces logical
  MXFP8 grads over the parameter group's DP/EP_DP process group before copying
  them into fp32 main grad shards. This preserves the old DDP averaging
  semantics. The reduce-scatter path already handled logical weights.
- The optimizer memory summary now accounts for logical MXFP8 BF16 grad sinks
  separately from normal FP32 DDP grad buckets and prints the routed MXFP8 RHS
  cache footprint when caches are available at optimizer construction time.
- Verified:
  - `py_compile` for routed experts/model/block/optimizer.
  - Focused tests:
    `scaled_grouped_mm_q_test.py` and `rowwise_fp8_config_test.py`
    (`36 passed`).
  - CUDA routed-expert smoke: fp8-only anchors have no `.grad`, while logical
    `w_up_gate` and `w_down` BF16 store grads are populated through the sink.
  - 2-rank CUDA `MultiGroupDistributedDataParallel` smoke: ordinary dense
    params get DDP buckets, fp8-only routed expert anchors do not, and logical
    expert BF16 Wgrad sinks are populated after backward/finalize.
- This should reduce the training-time grad/DDP-bucket memory for routed expert
  anchors, but it still does not remove the bf16 anchor weight storage itself.
  The next memory slice is to replace or deallocate that anchor storage after
  checkpoint/load and optimizer copy-back semantics are proven.

2026-05-09 sixth slice:

- Added `MXFP8ExpertWeight.release_anchor_storage()`. Once fp32 main params and
  both MXFP8 RHS cache orientations exist, the routed bf16 expert anchor
  `nn.Parameter` storage is replaced by a one-element zero-stride placeholder
  with the same logical shape, dtype, and device. This keeps module parameter
  traversal and grouped-mm shape checks working while removing the full bf16
  resident weight tensor.
- `MoEFusedV2Optimizer` now refreshes logical MXFP8 stores from fp32 main params
  during initialization, then releases routed expert anchor storage. Subsequent
  optimizer copy-back refreshes only the MXFP8 stores when anchors are released;
  it no longer writes a bf16 debug copy.
- Routed expert `refresh_rowwise_fp8_cache()` now detects released anchors and
  only rebinds legacy cache aliases to the existing logical MXFP8 stores. It
  refuses to prequantize from released placeholders; optimizer main-param
  copy-back must be the source of truth after release.
- The bf16 grouped-mm fallback now raises if `fp8_only_params=True` and anchor
  storage has been released. After this point, rowwise FP8 is no longer just an
  optimization; it is required because the full bf16 routed expert weights are
  intentionally gone.
- The optimizer memory summary now excludes logical MXFP8 routed expert
  bf16-equivalent weight size from resident model-param storage, keeps it for
  BF16 grad-sink accounting, and includes the two routed MXFP8 RHS cache
  footprints.
- Verified:
  - `py_compile` for the changed MoE/optimizer files.
  - Focused tests:
    `scaled_grouped_mm_q_test.py` and `rowwise_fp8_config_test.py`
    (`38 passed`).
  - CUDA released-anchor routed smoke: local `w_up_gate` storage dropped from
    32768 bytes to 2 bytes and `w_down` from 16384 bytes to 2 bytes in the tiny
    test shape, while rowwise FP8 forward/backward still populated logical
    BF16 Wgrad sinks.
  - 2-rank CUDA `MultiGroupDistributedDataParallel` smoke with released anchors:
    DDP still worked with parameter references intact, routed anchors remained
    out of grad buckets, and logical Wgrad sinks were populated.
- Still not done:
  - Shared experts are still bf16 params plus FP8 caches.
  - Eval-only/model-only loading still uses real model params; the release path
    is currently optimizer-owned training plumbing.
  - Full end-to-end training/checkpoint save-load should be run before treating
    this as production-safe.

2026-05-09 seventh slice:

- Replaced the MoE-specific logical weight implementation with a generic
  `FP8WeightStore` plus explicit `FP8WeightCacheSpec` layout transforms.
  The old `MXFP8ExpertWeight` compatibility shim was removed after call sites
  moved to generic store APIs. This removes the brittle name-based orientation
  logic and lets future users attach arbitrary FP8 cache layouts to other
  weights, e.g. shared experts or attention projections.
- Routed experts now construct `FP8WeightStore` instances with explicit
  grouped-mm cache specs:
  - up/gate forward RHS: transpose last two dims; dgrad RHS: logical layout.
  - down forward RHS: logical layout; dgrad RHS: transpose last two dims.
- Shared experts now also own `FP8WeightStore` instances:
  - shared up/gate logical weight `[D, E*2H]` caches as `[1, D, E*2H]` for
    forward and `[1, E*2H, D]` for dgrad.
  - shared down logical weight `[E, H, D]` caches as `[E, H, D]` for forward
    and `[E, D, H]` for dgrad.
  - shared anchors are skipped by DDP/optimizer when
    `rowwise_fp8.fp8_only_params=True`, then released after optimizer
    initialization just like routed expert anchors.
- Extended `scaled_grouped_mm_q_fp8_weight()` with
  `wgrad_sink_squeeze_first_dim`. This keeps the kernel wrapper generic while
  handling the shared up/gate case where the grouped-mm grad anchor is
  `[1, D, E*2H]` but the logical gradient sink must be `[D, E*2H]`.
- Added generic module hooks (`named_fp8_weight_stores`,
  `zero_fp8_weight_store_grads`, `sync_fp8_weight_store_grads_from_anchor`,
  etc.) while preserving the older MoE-specific method names as wrappers so the
  transition can remain staged.
- `MoEFusedV2Optimizer` now discovers generic FP8 weight stores first, falls
  back to the older MoE-specific name if needed, and accounts for arbitrary
  named FP8 caches in the memory summary.
- Shared experts now fail closed if the normal bf16 fallback is called after
  fp8-only anchor storage has been released.
- Verified:
  - `py_compile` for the changed FP8/MoE/DDP/optimizer files.
  - Focused tests:
    `rowwise_fp8_config_test.py`, `shared_experts_rowwise_fp8_test.py`, and
    `scaled_grouped_mm_q_test.py` (`42 passed`).
  - CUDA shared fp8-only smoke: refreshed caches from bf16 shared weights,
    released both shared bf16 anchor storages to one-element placeholders, ran
    rowwise FP8 forward/backward, and populated logical BF16 grads with shapes
    `(512, 2048)` for up/gate and `(2, 512, 512)` for down.
- Still not done:
  - End-to-end multi-rank training with shared fp8-only enabled should be run
    for memory/loss/throughput comparison.
  - The generic store is still optimized for grouped-mm RHS caches; attention
    projection support will need a regular-mm FP8 kernel adapter and matching
    cache specs.

2026-05-09 eighth slice:

- Changed `MoERowwiseFP8Config.fp8_only_params` default from `False` to `True`.
  Rowwise FP8 now uses fp8-only parameter storage by default, while explicit
  `fp8_only_params=False` remains the opt-out for compatibility, debugging,
  or checkpoint/eval paths that need normal bf16 model parameter storage.
- Verified:
  - Focused tests:
    `rowwise_fp8_config_test.py` and `shared_experts_rowwise_fp8_test.py`
    (`24 passed`).

2026-05-09 ninth slice:

- PP exposed a gap in the staged fp8-only plumbing: `GRAD_ACC_IN_FP32=True` and
  `GRAD_REDUCE_IN_FP32=True` only affected normal DDP bucket parameters. FP8
  logical weight stores were still accumulating Wgrad side-channel tensors into
  `grad_bf16`, then converting to FP32 at optimizer collection time.
- Added an FP32 accumulation mode to `FP8WeightStore`. The optimizer enables it
  when `model_has_grad_accum_fp32_buffer=True`, so the fp8-only logical weights
  now follow the same accumulation precision knob as normal parameters. The
  default remains BF16 accumulation when that config is off.
- Reworked optimizer grad-norm computation to explicitly compute local norms in
  FP32 before cross-rank norm reductions. This avoids low-precision norm
  overflow hiding as an `inf` metric when the local gradients are finite.
- Temporarily added nonfinite main-grad diagnostics before clipping. Those
  diagnostics identified the bad source and were later removed from the hot
  optimizer path because the unconditional CUDA scalar check introduced a
  per-step synchronization warning under sync-debug mode.
- The PP debug log identified `module.blocks.1.routed_experts.w_up_gate` on
  rank 1 as the source: the incoming Wgrad was finite but enormous
  (`max_abs ~= 5e32`) before optimizer communication. This points at stale or
  corrupted saved LHS data in Wgrad, not optimizer scaling.
- Fixed the likely PP hazard in `scaled_grouped_mm_q()` and
  `scaled_grouped_mm_q_fp8_weight()`: when backward will reconstruct `mat_a`
  from prequantized rowwise LHS q/scales, forward now saves cloned q/scales
  instead of references. Rowwise MoE can pass q/scales backed by reusable
  dispatch buffers, and PP may delay backward until those buffers have been
  reused by later microbatches.
- Also refreshed shared-expert owner metadata in
  `_sync_shared_rowwise_fp8_weight_anchors()`. This matters after PP deepcopy
  and split because the fp8-only anchor-skip logic depends on the owner weakref.
- Verified:
  - `py_compile` for `fp8_weight.py`, `moe_optimizer.py`, `block.py`, and
    `scaled_grouped_mm.py`.
 - Focused tests:
    `shared_experts_rowwise_fp8_test.py`, `rowwise_fp8_config_test.py`, and
    `scaled_grouped_mm_q_test.py` (`45 passed`).

2026-05-09 tenth slice:

- The PP stale-buffer fix was temporarily narrowed so it only copied LHS
  q/scales when the producer marked them as borrowed workspace.
- Fresh q/scales produced by local ops, e.g. the SwiGLU hidden activation
  quantization and `OlmoMXFP8Tensor` gradient wrappers, keep the cheaper
  save-by-reference behavior. This preserves the PP correctness fix without
  adding clone overhead to every rowwise FP8 grouped-mm.
- Superseded by the eleventh slice below: the earlier assumption that BF16
  grouped-mm was protected by normal autograd tensor semantics was wrong for the
  EP no-sync rowwise symmetric-buffer path. BF16 can also save a mutated
  `dispatch_out` for Wgrad because the mutation is outside normal autograd
  version tracking.
- Verified:
  - `py_compile` for `scaled_grouped_mm.py`, `routed_experts.py`, and
    `scaled_grouped_mm_q_test.py`.
  - Focused tests:
    `scaled_grouped_mm_q_test.py` (`20 passed`) plus
    `rowwise_fp8_config_test.py` and `shared_experts_rowwise_fp8_test.py`
    (`25 passed`).

2026-05-09 eleventh slice:

- Added a focused correctness note:
  `/workspace/dev_notes/pipeline_parallel/bugs/pp_rowwise_dispatch_buffer_lifetime_bug.md`.
- New BF16 debug evidence shows that `PP + EP no-sync rowwise` can mutate the
  saved routed up/gate Wgrad LHS before grouped-mm backward. Example BF16 log:

  ```text
  [OLMO_GROUPED_MM_DEBUG_SAVED_MATA] | rank=1 local_rank=1 | backward_CHANGED | seq=7 | mode=full | changed=245170774/335544320 | max_abs_diff=8.156250e+00 | ref_max_abs=5.656250e+00 | current_max_abs=5.781250e+00 | mat_a_shape=(81920, 4096) | mat_a_dtype=torch.bfloat16 | mat_a_ptr_fwd=46443530752 | mat_a_ptr_bwd=46443530752 | mat_a_offset_fwd=0 | mat_a_offset_bwd=0 | mat_a_version_fwd=0 | mat_a_version_bwd=0 | mat_b_shape=(8, 4096, 8192) | input_grad_out_ptr=46443530752
  ```

- The important part is `mat_a_ptr_fwd == input_grad_out_ptr` and most elements
  changing while the version counter remains `0`. The saved Wgrad LHS is the
  reusable symmetric `dispatch_out` buffer, and the mutation is invisible to
  PyTorch's autograd version checks.
- Therefore the original FP8 NaN/Inf was a symptom of a broader dispatch-buffer
  lifetime bug. BF16 can train with plausible loss because stale BF16 values are
  finite and activation-like; stale FP8 q/scales can dequantize to enormous
  values.
- Current mitigation status:
  - FP8 routed up/gate q/scales need the same lifetime fix as BF16.
  - BF16 routed up/gate remains vulnerable in the risky PP no-sync rowwise
    configuration unless a larger BF16 clone or a lifetime-safe buffer scheme is
    added.
- Preferred fix is PP-aware dispatch payload storage keyed by in-flight
  microbatch/lane, for both BF16 `dispatch_out` and FP8
  `dispatch_out_q/scales`. This is better than cloning because the observed
  BF16 activation snapshot is about 640 MiB for `(81920, 4096)`.
- The BF16 saved-`mat_a` and FP8 borrowed-q/scales mutation checkers were
  temporary kernel instrumentation. They were useful for this diagnosis but are
  not part of the steady-state implementation.

2026-05-09 twelfth slice:

- Started the lifetime-safe rowwise dispatch payload refactor.
- Added the design to
  `/workspace/dev_notes/pipeline_parallel/bugs/pp_rowwise_dispatch_buffer_lifetime_bug.md`: use an
  autograd-owned symmetric-memory lease pool instead of schedule-derived
  `layer + microbatch` slots.
- First implementation scope:
  - BF16 rowwise `dispatch_out` can come from a lease.
  - FP8 rowwise `dispatch_out_q/scales` can come from one lease owning both
    tensors.
  - The rowwise dispatch autograd context releases the lease after dispatch
    backward consumes the routed-expert dgrad.
  - The first slice leaves `ep_no_sync_share_dispatch_out=True` on the existing
    shared-buffer path, which covers the per-layer recompute configuration.
- The pool prewarms `OLMO_MOE_ROWWISE_DISPATCH_OUT_LEASE_SLOTS` slots, defaults
  to `1`, grows before `dry_run_done`, and freezes after dry run so real
 training cannot silently allocate extra symmetric-memory slots.
- The lease pool makes the temporary FP8 clone workaround removable once the
  leased q/scales prove stable before Wgrad.

2026-05-09 thirteenth slice:

- After the used-row BF16 debug stopped reporting real saved-LHS mutation, moved
  the FP8 routed up/gate LHS clone behind a temporary lifetime flag.
- Superseded by the fourteenth slice below: the clone flag is now removed
  entirely, and reusable q/scales must be protected by leases rather than hidden
  copies.
- Validation command:

  ```bash
  pytest -q src/test/nn/moe/v2/rowwise_fp8_config_test.py src/test/nn/moe/scaled_grouped_mm_q_test.py
  ```

  Result: `41 passed`.

- The temporary FP8 saved-LHS mutation checker used for this PP validation has
  since been removed from the hot path after the lease lifetime stabilized.

2026-05-09 fourteenth slice:

- Removed the remaining `clone_for_backward` API and implementation from
  `ScaledGroupedMMPrequantizedLHS`, routed expert forwarding, and rowwise
  dispatch call sites.
- The new contract is simpler: prequantized LHS q/scales are saved by reference.
  If a producer hands out reusable workspace, it must also provide a correct
  lifetime owner such as the rowwise dispatch lease.
- Removed stale clone-specific test assertions and kept coverage that routed
  rowwise FP8 forwards the prequantized LHS into both up/gate and down grouped
  MMs.

2026-05-09 fifteenth slice:

- Generalized the rowwise lifetime lease path beyond dispatch output.
- BF16 rowwise now leases:
  - `dispatch_out`
  - `combine_out` when symmetric combine-output is enabled
  - `combine_gather` when symmetric gather storage is enabled for router-prob
    gradients
- FP8 rowwise continues to lease `dispatch_out_q/scales`; the FP8 combine path
  has no symmetric combine-gather equivalent, and `combine_in_q/scales` remains
  a backward grad-output destination rather than a forward payload read in
  combine backward.
- TBO rowwise now passes the dispatch lease into dispatch autograd too, instead
  of relying only on lane slots.
- Added
  `OLMO_MOE_ROWWISE_LIFETIME_LEASE_SLOTS` as the generic prewarm knob. The
  older `OLMO_MOE_ROWWISE_DISPATCH_OUT_LEASE_SLOTS` is still accepted.
- Added a BF16 combine autograd unit test that checks both lease release and the
  shifted `ctx.needs_input_grad` index for router-prob gradients.
- Validation:

  ```bash
  pytest -q src/test/nn/moe/v2/rowwise_fp8_comm_test.py src/test/nn/moe/v2/ep_no_sync_tbo_rowwise_test.py
  pytest -q src/test/nn/moe/v2/rowwise_fp8_config_test.py src/test/nn/moe/scaled_grouped_mm_q_test.py src/test/nn/moe/v2/shared_experts_rowwise_fp8_test.py src/test/nn/moe/v2/symm_mem_vdev2d_scaled_test.py
  ```

  Results: `8 passed` and `50 passed`.

2026-05-09 recompute lease policy update:

- Non-reentrant checkpointed forwards do not need rowwise lifetime leases in
  either the original forward or the recompute forward: backward rematerializes
  the payloads rather than consuming the original saved tensors.
- Updated the MoE checkpoint context to mark both phases, and changed rowwise
  and TBO-rowwise paths to acquire lifetime leases only when
  `torch.is_grad_enabled() and not is_activation_checkpointing()`.
- In checkpointed forwards, optional resident symmetric `combine_out` and
  `combine_gather` staging are disabled; they fall back to temporary tensors.
  The dispatch output remains symmetric because it is the rowwise PUT
  destination.
- Validation:

  ```bash
  pytest -q src/test/nn/moe/v2/rowwise_fp8_comm_test.py src/test/nn/moe/v2/ep_no_sync_tbo_rowwise_test.py
  ```

  Result: `8 passed`.

2026-05-09 PP dry-run lease prewarm update:

- PP dry run can hang if a rowwise lifetime lease pool grows dynamically inside
  the pipeline schedule, because symmetric-memory allocation/rendezvous is not
  aligned across PP ranks at that point.
- If `OLMO_MOE_ROWWISE_LIFETIME_LEASE_SLOTS` is unset, the MoE train module now
  scans the local PP schedule after construction, computes the per-stage live
  forward high-water, and prewarms that many lease slots before dry run.
- Non-PP keeps the lean default of one lifetime slot for non-checkpointed
  rowwise blocks.
- This schedule-derived count does **not** replace the lease system. The
  schedule answers "how many slots should exist?" while the lease answers "which
  slot is still owned by a not-yet-backwarded forward?"
- The high-water scan increments per-stage outstanding forwards on `FORWARD`,
  decrements on `FULL_BACKWARD`, and takes the max. It is per-stage because each
  MoE block owns its own lease pool; summing across local stages would over-size
  each pool.
- The env knob remains an override for experiments or schedules whose lifetime
  behavior we want to size manually.

2026-05-09 debug cleanup:

- Removed the temporary grouped-mm saved-`mat_a` mutation checker and the
  scaled-grouped-mm FP8 saved-LHS q/scales mutation checker from hot kernel
  paths.
- Removed the dry-run symmetric-memory/activation print block from
  `MoEV2TransformerTrainModule.train_batch()`.
- Removed dead TBO memory logging hooks from `MoEFusedV2Transformer`.
- Removed temporary FP8 grad diagnostics from `FP8WeightStore` and
  `MoEFusedV2Optimizer`, including the `torch.isfinite(total_grad_norm).item()`
  probe that caused sync-debug warnings during every optimizer step.

2026-05-09 PP lease sizing update:

- The first schedule-derived prewarm used one rank-wide max high-water for all
  local virtual PP stages. That was correct but over-sized later local stages
  in interleaved schedules. Example `PP=8, mb=32`: rank 0 needs 16 live slots
  for stage 0 but only 8 for stage 8.
- The train module now computes high-water per local stage and passes a
  per-model-part slot count into symmetric-buffer prewarm. This removes
  avoidable resident symmetric memory without weakening the lease correctness
  boundary.
- For `OLMoE3-dev-260429-l002.py` (`BF16 rowwise`, `PP=8`,
  `PER_LAYER_RECOMPUTE=False`, `MICRO_BSZ=1`), one BF16 `dispatch_out` lease
  slot is about `40960 * 3072 * 2 ~= 0.234 GiB`. The fixed per-stage sizing
  still leaves substantial expected overhead versus the old one-slot path,
  because the old path reused `dispatch_out` across delayed PP backwards and
  could corrupt routed up/gate Wgrad.
