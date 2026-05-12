# Rowwise FP8 EP No-TBO Assessment

Date: 2026-05-06

## Summary

The current MoE rowwise FP8 path is good enough for controlled debugging and
short training runs with EP no-sync rowwise all-to-all and TBO disabled. It is
not yet a path I would enable as a broad production default.

Update after the tensor-subclass prototype: the EP no-TBO path now works through
the debug train script with FP8 enabled. The implementation no longer relies
only on side-channel q/scales at the critical backward edges. Instead it can
return an `OlmoMXFP8Tensor`, a tensor subclass that packages the MXFP8 qdata and
row scales as one autograd-edge object.

Update after removing FP8 mirror buffers: the rowwise FP8 EP path no longer
allocates capacity-sized bf16 `dispatch_out` and `combine_in` symmetric buffers.
Those were only acting as autograd/shape plumbing while the real communication
payload lived in q/scales. The path now allocates q/scales symmetric buffers and
uses a scalar-storage expanded tensor as the high-precision-shaped autograd edge.

The implementation has the right high-level shape:

- fail closed to CUDA SM100+ and `block_size=32`
- keep rowwise communication payloads in MXFP8 instead of dequantizing around
  dispatch/combine
- prequantize expert weights and transposed weights for forward and dgrad
- fuse routed SwiGLU activation with quantization for the down projection input
- avoid saving bf16 dispatched activations when the prequantized LHS can be used
  during backward
- keep combine-backward -> down-GMM-backward dgrad in FP8 via a tensor-subclass
  gradient payload
- keep SwiGLU-backward -> up-GMM-backward dgrad in FP8 via the same payload
- avoid capacity-sized bf16 mirror buffers for FP8 dispatch output and combine
  input
- explicitly fail TBO for FP8 until per-lane q/scale buffers exist

The main concern is now compile robustness rather than pure autograd
correctness. Vanilla autograd can move the tensor subclass across custom
Function boundaries, but AOTAutograd/Inductor currently treats backward-created
subclass values as fake buffers. The rowwise FP8 expert path is therefore kept as
an eager island with `@torch.compiler.disable` while the surrounding model still
compiles.

## Tensor Subclass Update

New implementation pieces:

- `src/olmo_core/kernels/mxfp8_tensor.py`
- `OlmoMXFP8Tensor` is a narrow wrapper subclass for rank-2 MXFP8 tensors.
- It carries `qdata: float8_e4m3fn`, `scales: float8_e8m0fnu`, `block_size`,
  `orig_dtype`, and a `prefer_triton` flag.
- It can be built from high-precision tensors or existing q/scales.
- Generic torch ops conservatively dequantize through `__torch_dispatch__`.
- Specialized consumers can call `as_scaled_grouped_mm_prequantized_lhs()` to
  avoid dequantizing.

Current backward flow:

```text
combine backward
  -> returns OlmoMXFP8Tensor(q, scales)
  -> down grouped-mm backward receives subclass as grad_out
  -> dgrad uses q/scales as prequantized LHS
  -> wgrad dequantizes grad_out once because F.grouped_mm expects bf16

SwiGLU backward
  -> computes grad_up_gate in bf16/fp32 math
  -> quantizes once into OlmoMXFP8Tensor
  -> up grouped-mm backward receives subclass as grad_out
  -> dgrad uses q/scales as prequantized LHS
  -> wgrad dequantizes grad_out once
```

This is not a fully FP8 backward for every quantity. It specifically removes the
bad `FP8 -> DQ -> BF16 -> Q -> FP8` hop between adjacent MoE backward ops where
the next consumer is a scaled grouped-mm dgrad. Expert weight gradients are still
computed through bf16 grouped-mm.

## Buffer Plumbing Update

Before this update, the FP8 rowwise path still requested bf16 `dispatch_out` and
`combine_in` symmetric tensors from the generic EP no-sync buffer allocator.
They were not the authoritative communication payload, but they were large:
capacity rows by hidden dim at bf16 dtype.

The current FP8 no-TBO path splits the allocation contract:

- generic EP buffers skip `dispatch_out` and `combine_in` when
  `rowwise_fp8.enabled=True`
- `get_ep_no_sync_rowwise_fp8_buffers()` allocates only:
  - `dispatch_out_rowwise_fp8_q`
  - `dispatch_out_rowwise_fp8_scales`
  - `combine_in_rowwise_fp8_q`
  - `combine_in_rowwise_fp8_scales`
- `_DispatchRowwiseFP8Autograd.forward()` returns a logical rank-2 tensor with
  the expected high-precision shape and dtype, but the tensor is an expanded
  scalar and has only one scalar of backing storage
- routed experts must consume the explicit q/scales payload, not the logical
  tensor contents
- `_RowwiseCombineWeightedFP8Autograd.backward()` returns an
  `OlmoMXFP8Tensor` backed by the FP8 symmetric q/scales buffer, preserving the
  combine-backward -> down-GMM-backward FP8 edge

This is a better short-term contract than bf16 mirror buffers. The remaining
design smell is that the q/scales payload is still passed as side-channel
arguments to routed experts rather than as one typed forward payload object.

Compile behavior:

- `torch.compile(..., backend="eager")` works with the subclass tests.
- The old broad `@torch.compiler.disable` on `RoutedExperts._forward_rowwise_fp8`
  has been removed.
- The remaining graph breaks are narrower: MXFP8 grouped-mm calls and the
  subclass-producing SwiGLU autograd boundary are kept opaque so AOTAutograd
  does not try to fake-buffer a backward-created `OlmoMXFP8Tensor`.
- The expensive normal-tensor math inside
  `_SwiGLUQuantizeRowsMXFP8Autograd.backward()` is routed through a compiled
  helper, controlled by `OLMO_MXFP8_COMPILE_SWIGLU_BWD=1` by default.
- Full AOT capture of the subclass-producing boundary still needs opaque custom
  ops/fake implementations for the q/scales representation or a fused backward
  op that avoids exposing subclass values to AOTAutograd.

TODO: make the FP8 path compiler-native instead of subclass/side-channel native.

- Primary remaining compile blocker: `OlmoMXFP8Tensor` is used as a backward
  gradient payload across custom autograd edges:

```text
combine backward -> OlmoMXFP8Tensor -> down grouped-mm backward
SwiGLU backward  -> OlmoMXFP8Tensor -> up/gate grouped-mm backward
```

- Secondary compile blocker: grouped-mm uses Python dataclass side channels such
  as `ScaledGroupedMMPrequantizedLHS/RHS` instead of explicit tensor-only custom
  op arguments.
- Short-term stance: keep `OlmoMXFP8Tensor` behind narrow graph breaks and
  compile the expensive normal-tensor math inside those boundaries.
- Medium-term fix: replace the Python payload contracts with explicit q/scales
  tensor arguments and real custom ops with fake/meta implementations:

```text
quantize bf16 -> q/scales
dequant q/scales -> bf16
SwiGLU + quantize
grouped-mm consuming q/scales
combine backward producing q/scales
```

- Long-term fix: either remove `OlmoMXFP8Tensor` from the training hot path, or
  make it a thin wrapper over compiler-legible custom ops rather than a general
  eager fallback tensor subclass.

## What Was Verified

Runtime command shape:

```bash
torchrun --rdzv-endpoint=localhost:18406 --nproc-per-node 4 \
  /workspace/OLMo-core/src/scripts/train/OLMoE3-dev-260429-m001-dbg.py \
  train OLMoE3-dev-260429-m001-dbg localhost \
  model.block.rowwise_fp8.enabled=true \
  trainer.max_duration.value=1 \
  trainer.max_duration.unit=steps \
  trainer.no_checkpoints=true \
  trainer.callbacks.checkpointer.enabled=false \
  trainer.callbacks.profiler.enabled=false
```

Observed result:

- forward/backward dry run completed
- one real training step completed
- rank 0 logged `[step=1/1,epoch=1]`
- `optim/step skipped=0.0`
- `optim/total grad norm=6.749`
- FP8 symmetric memory after mirror-buffer removal:
  `[symm_mem] step=0 rank=0 blocks=5 unique_storages=20 total=3.223 GiB`
- launcher exited with code 0 and `Training complete`

The combine backward `needs_input_grad` index was also corrected after removing
the old high-precision mirror-buffer argument, so `grad_probs` is keyed off the
actual `probs` input.

Focused tests:

```bash
python -m py_compile \
  src/olmo_core/kernels/__init__.py \
  src/olmo_core/kernels/scaled_grouped_mm.py \
  src/olmo_core/kernels/mxfp8_tensor.py \
  src/olmo_core/nn/moe/v2/comm.py \
  src/olmo_core/nn/moe/v2/routed_experts.py

python -m pytest -q \
  src/test/nn/moe/mxfp8_tensor_subclass_test.py \
  src/test/nn/moe/scaled_grouped_mm_q_test.py \
  src/test/nn/moe/v2/shared_experts_rowwise_fp8_test.py \
  src/test/nn/moe/v2/rowwise_fp8_config_test.py \
  src/test/nn/moe/v2/rowwise_fp8_comm_test.py
```

Result: `28 passed`.

Additional smoke:

```text
RoutedExperts + rowwise_fp8 + torch.compile(backend="inductor")
forward/backward completed on CUDA with the FP8 expert path disabled from AOT
capture via torch.compiler.disable.
```

The original refactor break was fixed by allowing
`shared_experts_forward1_rowwise_fp8()` to accept the flattened `[N, D]` tensor
that `ep_no_sync_rowwise.py` now passes, while still accepting the old
`[B, S, D]` form.

## Path Map

Config and shared expert helpers:

- `src/olmo_core/nn/moe/v2/fp8.py`
- `MoERowwiseFP8Config` validates `block_size=32` and checks CUDA/SM100.
- Shared expert FP8 helpers use `scaled_grouped_mm_q()` for up/gate and down.
- Shared expert weights are prequantized and refreshed from tensor `_version`.

Routed experts:

- `src/olmo_core/nn/moe/v2/routed_experts.py`
- `_forward_rowwise_fp8()` accepts optional prequantized dispatched inputs.
- Up/gate uses prequantized dispatched LHS when EP communication already
  produced q/scales.
- SwiGLU and quantization for the down projection input are fused.
- Down projection uses prequantized hidden LHS and cached RHS.

EP no-sync rowwise:

- `src/olmo_core/nn/moe/v2/ep_no_sync_rowwise.py`
- Activations are flattened to `[tokens, hidden]`.
- FP8 symmetric tensors are allocated for dispatch output and combine input:
  q is `float8_e4m3fn`, scales are `float8_e8m0fnu`.
- The FP8 path skips generic bf16 `dispatch_out` and `combine_in` allocation.
  Autograd shape plumbing uses a scalar-storage logical tensor instead.

Communication wrappers:

- `src/olmo_core/nn/moe/v2/comm.py`
- `_DispatchRowwiseFP8Autograd` quantizes input rows and writes q/scales via
  rowwise NVSHMEM dispatch.
- `_RowwiseCombineWeightedFP8Autograd` quantizes expert output, gathers q/scales,
  reduces routes in fp32/bf16, and computes `grad_probs` from saved gathered
  FP8 payloads when needed.

Grouped MM wrapper:

- `src/olmo_core/kernels/scaled_grouped_mm.py`
- `scaled_grouped_mm_q()` wraps `aten::_scaled_grouped_mm_v2`.
- Optional prequantized LHS/RHS avoids repeated quantization.
- Dgrad can use prequantized transposed RHS.
- Dgrad can now consume `OlmoMXFP8Tensor` as a prequantized `grad_out` LHS.
- Wgrad remains bf16 `F.grouped_mm`, which is better for optimizer quality and
  simpler than trying to train weights through an FP8 wgrad.

Tensor subclass wrapper:

- `src/olmo_core/kernels/mxfp8_tensor.py`
- `OlmoMXFP8Tensor` makes q/scales one tensor-like autograd payload.
- It is intentionally narrow and should be treated as a MoE FP8 internal
  carrier, not a general-purpose tensor replacement.

MXFP8 utility kernels:

- `src/olmo_core/kernels/mxfp8_utils.py`
- Triton kernels handle row quant/dequant, grouped scale swizzling, fused
  SwiGLU+quant, gathered-route reduction, and `grad_probs` dot products.
- The gathered-route reduction and `grad_probs` dot kernels should load MXFP8
  scales at compact `[rows, D / 32]` granularity and broadcast within each
  32-wide scale block. Loading scales at `[rows, D]` granularity repeats each
  scale 32 times and is a major bandwidth/instruction waste.

May 6, 2026 B200 benchmark after compact scale loading and launch-retune,
shape `N=16384, top_k=4, D=4096`:

```text
reduce_gathered_rows_from_mxfp8, bf16 out: 0.123 ms
reduce_gathered_rows_from_mxfp8, fp32 out: 0.152 ms
dot_gathered_rows_mxfp8_with_grad:       0.126 ms
```

Earlier same-session baseline before the compact scale-load fix:

```text
reduce_gathered_rows_from_mxfp8, fp32 out: 0.433 ms
dot_gathered_rows_mxfp8_with_grad:       1.265 ms
```

The compact gathered kernels are now the only CUDA implementation. The temporary
env selector and conservative legacy kernels were removed after the training
path moved to the compact behavior by default.

TBO:

- `src/olmo_core/nn/moe/v2/ep_no_sync_tbo_rowwise.py`
- FP8 currently fails closed for TBO:

```text
Rowwise FP8 is not implemented for no-sync TBO yet.
It needs per-lane symmetric q/scale buffers before two batches can be in flight.
```

That is the right behavior for now.

## Design Positives

The fail-closed runtime gate is good. FP8 only activates for CUDA, SM100+, and
`block_size=32`, which matches the assumptions in the MXFP8 kernels and
`aten::_scaled_grouped_mm_v2`.

The core performance idea is sound. Dispatch and combine avoid sending bf16
payloads through rowwise EP, and the routed expert compute consumes the
prequantized dispatched activations directly.

The cached RHS design is worth keeping. Prequantizing up/gate, down, and their
transposes once per weight version avoids expensive repeated weight
quantization. The `_version` checks are a practical fit for normal optimizer
updates.

The routed expert hot path has a good fusion point. Computing SwiGLU and
quantizing the down-projection input in one Triton pass avoids an obvious extra
activation read/write.

The tensor-subclass prototype improved the backward contract. The q/scales
payload is now one object at the autograd edge, so the previous "side channel
plus dummy high-precision tensor" contract is less exposed between combine,
SwiGLU, and grouped-mm backward.

The TBO boundary is honest. Failing closed is much better than trying to reuse a
single q/scale symmetric buffer set with two batches in flight.

## Main Risks

The biggest remaining risk is compile integration. Tensor subclasses can cross
ordinary custom autograd boundaries, but AOTAutograd currently does not like a
backward-created subclass value becoming part of the captured backward graph.
The eager island is acceptable for making the path run, but it means the FP8
expert body is not fully compiled.

The forward-side implicit tensor contract still exists between rowwise comm and
routed experts. In the FP8 path, `_DispatchRowwiseFP8Autograd.forward()` returns
a high-precision-shaped logical tensor, but that tensor is not the authoritative
forward payload and intentionally does not contain the real row values. The real
payload is `dispatch_out_q` plus `dispatch_out_scales`, passed separately into
`RoutedExperts.forward()`. The tensor subclass helps the backward edges, but
forward dispatch still has this side-channel shape.

The LHS prequantized object does not encode enough of the contract. It stores
shape and whether scales are already blocked, but it does not store `block_size`,
active row count, or offsets. The grouped-mm wrapper therefore relies on the
caller passing matching `offs` and on the CUDA grouped-mm op ignoring capacity
tail rows. The recent no-host-sync change is good for speed, but this invariant
deserves a direct CUDA test with capacity rows greater than `offs[-1]`.

The runtime support check is slightly indirect. `MoERowwiseFP8Config` checks
`torch.nn.functional.scaled_grouped_mm`, while the implementation actually calls
`torch.ops.aten._scaled_grouped_mm_v2.default`. Those are likely coupled in the
current torch build, but the check should eventually validate the exact op used.

The shared expert FP8 path had a stale rank-3 input assumption after the EP
refactor. That exact bug is fixed, but it is a symptom that shape contracts are
not centralized. Shared experts and routed experts each have their own FP8 cache
logic and grouped-mm setup.

Coverage is still smoke-test heavy. Existing unit tests use CPU stubs for many
paths, which is useful for contracts, but they do not prove GPU numeric error or
gradient behavior across the real NVSHMEM communication path.

There is minor type/config debt. `MoERowwiseFP8ScaleMode` currently has one mode
and is not meaningfully used, and `normalize_rowwise_fp8_config()` annotates
`Any` without importing it. The latter is harmless at runtime because postponed
annotations are enabled, but it is still type hygiene debt.

## Speed Notes

The current path should be materially faster than bf16 rowwise EP when
communication is the bottleneck because dispatch/combine payload bytes drop from
`2 * D` to roughly `D + D / 32` bytes per row.

The remaining expensive pieces are:

- quantizing source rows before dispatch
- doing two rowwise puts for q and scales
- gathering q and scales separately during combine
- dequantizing FP8 operands for grouped-mm weight-gradient paths
- running SwiGLU backward as eager PyTorch math before requantizing the gradient
- keeping temporary gathered q/scales when `grad_probs` is needed

The removed `offs[-1].item()` sync was important. Host scalar reads inside the
FP8 backward path would make overlap much worse.

## Grouped-MM Backward Wgrad Gap

The low-level MXFP8 grouped-mm primitive we currently use is forward-shaped:

```text
A_q/scales: [M, K]
B_q/scales: [G, K, N]
offs:       [G]
out:        [M, N] bf16
```

This shape covers routed-expert forward and dgrad:

```text
forward:  y      = x        @ W
dgrad:    grad_x = grad_y   @ W.T
```

Both can be expressed as `[M, K] x [G, K, N] -> [M, N]`, so they can use
`aten::_scaled_grouped_mm_v2` / `mx8mx8bf16_grouped_mm`.

`torch.nn.functional.scaled_grouped_mm` does not remove the need for our custom
autograd wrapper. In the local torch build tested here (`2.11.0+cu128`), the
public Python API is a thin wrapper around `torch._scaled_grouped_mm_v2`. The
dispatcher has an autograd registration, but calling backward through the op
with MXFP8 q/scales fails with:

```text
RuntimeError: derivative for aten::_scaled_grouped_mm_v2 is not implemented
```

So `F.scaled_grouped_mm` is a forward kernel entry point, not a complete
training-path abstraction. Even if upstream adds a derivative later, it still
has to answer the same design question: how to compute dgrad/wgrad for the
original high-precision operands without materializing both FP8 operands as
bf16.

Weight gradient has a different shape:

```text
grad_W[g] = x_g.T @ grad_y_g

x_q/scales:      [M, K]
grad_y_q/scales: [M, N]
offs:            [G]
grad_W:          [G, K, N]
```

That is a segmented reduction over rows. The current `_ScaledGroupedMMQFunction`
does not have an MXFP8 primitive for this shape, so it falls back to bf16
`F.grouped_mm` for `grad_b`. When both operands are available only as MXFP8
payloads, the fallback launches two dequant kernels:

- dequantize saved activation `mat_a_q/scales` to bf16
- dequantize `grad_out` q/scales to bf16

Then it computes bf16 grouped-mm for the weight gradient. This explains the two
`_triton_mxfp8_dequantize_dim0` kernels observed inside
`_ScaledGroupedMMQFunctionBackward`.

The theoretical way to remove both dequant kernels is an MXFP8 grouped wgrad
path:

```text
mxfp8_grouped_wgrad(
    act_q:          [M, K] float8_e4m3fn,
    act_scales:     [M, K / 32] float8_e8m0fnu,
    grad_q:         [M, N] float8_e4m3fn,
    grad_scales:    [M, N / 32] float8_e8m0fnu,
    offs:           [G] int32,
    out_grad_weight:[G, K, N] bf16 or fp32,
)
```

Internally it would dequantize into registers/fragments, accumulate over each
group's row range, and write the grouped weight gradient without materializing
either bf16 operand. This is no longer the active plan for OLMo's rowwise FP8
path; Wgrad stays on global DQ + BF16 `grouped_mm`.

There were two implementation routes under consideration:

1. Use the existing `aten::_scaled_grouped_mm_v2` 2D/2D grouped shape. This was
   prototyped and then removed. It reached a native MX8xMX8 grouped GEMM backend,
   but required transposed q/scales, grouped-K scale reblocking, per-group token
   counts divisible by 32, and host-side offset inspection. Profiling showed the
   transpose/reblock preparation cost erased the expected gain.

2. Build a custom grouped wgrad kernel that consumes the natural rowwise
   q/scales layouts `[M, K]` and `[M, N]` directly, handles non-multiple-of-32
   row tails, and writes `[G, K, N]`. This avoids materialized DQ and avoids
   forcing transposed/reblocked q/scales, but it is a larger kernel project.

Route 1 is no longer in the code. Route 2 is also not on the current roadmap.
For now, the routed EP path should keep the simple Wgrad fallback and spend
engineering effort on avoiding forward-time weight quantization, removing
compiler islands, and improving Q/DQ kernels where they remain unavoidable.

## Specialized Rowwise FP8 Plan

If we are willing to own a specialized rowwise+FP8 EP path, the right foundation
is to separate logical routed rows from physical expert-buffer rows.

Current rowwise routing treats `dst_rows/src_rows` as direct indices into dense
rank-major expert buffers. For FP8, we can instead define:

```text
active_count[e]  = actual rows received for local expert e
padded_count[e]  = round_up(active_count[e], 32)
physical_base[e] = cumsum(padded_count)
physical_row     = physical_base[e] + source_prefix[e, src_rank] + pos_in_source_bucket
padded_offs      = cumsum(padded_count)
```

The router/combine side still sees only logical tokens and real route maps. The
expert side sees padded physical groups whose sizes are convenient for MXFP8
GEMM and wgrad. Pad rows are real storage but should never route back to the
user output.

Implementation plan:

1. Build FP8-specific route metadata.

   Add a rowwise-FP8 route-map builder that returns both the existing logical
   `dst_ranks/dst_rows` contract and new physical metadata:

   ```text
   dst_rows_physical: [tokens, top_k]
   active_count_per_local_expert: [E_local]
   padded_count_per_local_expert: [E_local]
   padded_offs: [E_local]
   physical_capacity: sum(padded_count_per_local_expert)
   valid_physical_rows or row_owner metadata if needed
   ```

   This is the point where per-expert 32-row alignment belongs. It should use
   device tensors and avoid host scalar reads on the hot path.

2. Allocate FP8-native physical buffers.

   Replace the current rowwise-FP8 buffers:

   ```text
   dispatch_out_q:      [rank_capacity, D]
   dispatch_out_scales: [rank_capacity, D / 32]
   combine_in_q:        [rank_capacity, D]
   combine_in_scales:   [rank_capacity, D / 32]
   ```

   with physical padded capacity:

   ```text
   dispatch_out_q:      [physical_capacity, D]
   dispatch_out_scales: [physical_capacity, D / 32]
   combine_in_q:        [physical_capacity, D]
   combine_in_scales:   [physical_capacity, D / 32]
   ```

   Keep the dtype split; do not reintroduce bf16 mirror buffers. The capacity
   computation and pre-warm allocation should use this physical shape.

3. Specialize dispatch PUT for padded physical rows.

   `rowwise_dispatch_put_scaled` can continue to quantize source rows and PUT q
   plus scales, but it should consume `dst_rows_physical`. The kernel does not
   need to know about logical rows. It only writes valid routed rows.

   We also need a cheap pad-row init policy. Since padded rows participate in
   GMM reductions, they must be mathematically zero. Options:

   - zero all physical q/scales buffer once per layer/step before dispatch
   - zero only pad ranges per expert with a small device kernel
   - have dispatch/init kernel fill pad ranges while building route metadata

   The second or third option is preferable once the layout is stable.

4. Run routed experts on padded physical groups.

   Pass `padded_batch_size_per_local_expert` or `padded_offs` into
   `RoutedExperts._forward_rowwise_fp8`. Forward and dgrad then naturally use
   `[physical_capacity, hidden]` operands and `offs=padded_offs`.

   This gives the MXFP8 grouped-mm path aligned groups:

   ```text
   up/gate: dispatch_out_padded @ W_up_gate
   down:    hidden_padded       @ W_down
   ```

   The output remains physical padded rank-major rows. Pad rows can stay zero or
   garbage after down-proj as long as combine never reads them; wgrad correctness
   still prefers zero pad inputs on both activations and gradients.

5. Specialize combine GET for logical output rows.

   Combine should use the same logical `src_ranks` and physical `src_rows` to
   gather only real routed rows. It can keep reducing q/scales directly to bf16
   output. Pad rows are never gathered.

   For `grad_probs`, avoid saving full gathered q/scales unless needed. If
   router-prob gradients are required, the current gathered-q/scales save is
   correct but expensive. A specialized path could compute `grad_probs` during
   combine forward/backward using a fused dot instead of storing the full
   gathered payload.

6. Specialize combine backward.

   Today combine backward materializes:

   ```text
   weighted_flat = grad_out[:, None, :] * probs[:, :, None]
   ```

   and then quantizes/PUTs that flat bf16 tensor. A specialized FP8 kernel should
   fuse:

   ```text
   grad_out * route_prob -> rowwise MXFP8 quantize -> NVSHMEM PUT
   ```

   directly into `combine_in_q/combine_in_scales` using physical destination
   rows. This removes the `weighted_flat` allocation and one extra read/write of
   bf16 data.

7. Wgrad strategy after padding.

   Keep Wgrad on the simple fallback:

   ```text
   act_q/scales  -> DQ -> act_bf16
   grad_q/scales -> DQ -> grad_bf16
   grad_W = grouped_mm(act_bf16.T, grad_bf16)
   ```

   The 2D/2D workaround was removed, and a natural-layout MXFP8 Wgrad kernel is
   not an active target. Padding can still help dispatch/combine and forward/dgrad
   layout contracts, but it should not be justified by a future Wgrad kernel.

8. Compiler/custom-op cleanup.

   Once the buffer and route contracts are stable, wrap the FP8 dispatch,
   combine, fused combine-backward, and possibly wgrad kernels as explicit
   custom ops with fake/meta implementations. That is the cleaner route to
   removing the current eager island and avoiding tensor-subclass surprises under
   AOTAutograd.

9. Validation gates.

   Add tests in this order:

   - single-rank route-map test proving physical rows are 32-aligned and logical
     routes are unchanged
   - CUDA dispatch/combine roundtrip with padded physical capacity and dropped
     routes
   - routed expert forward/dgrad against bf16 reference with pad rows present
   - wgrad test where pad rows are nonzero before init and the specialized path
     still matches reference after pad zeroing
   - multi-rank non-TBO EP smoke with FP8 enabled
   - profiler check that bf16 dispatch/combine mirror buffers are absent and
     the old DQ/DQ/bf16-wgrad sequence is reduced or gone in the target cases

This specialization is a meaningful code split, but it makes the contracts much
less awkward. The generic rowwise path can stay bf16-oriented; the FP8 path can
own padded physical layout, q/scales buffers, and wgrad-friendly invariants.

The next speed wins are probably in communication fusion, cache placement, and
compiler cleanup rather than a new Wgrad kernel:

- refresh expert weight prequant caches explicitly after optimizer model-param
  sync so forward does not quantize weights lazily inside the training step
- fuse SwiGLU backward with MXFP8 quantization so it returns q/scales directly
  instead of running eager fp32/bf16 PyTorch ops plus a separate quantization
- fuse q/scales rowwise dispatch into one extension-level operation if possible
- fuse combine gather and route reduction more deeply to reduce temporary
  gathered buffers
- remove the eager-island limitation by wrapping FP8 q/scales operations as
  compiler-friendly custom ops with fake implementations
- add a device-side active-row-aware dequant path if capacity-factor overhead
  shows up in profiles
- cache tiny shared-expert `offs` tensors if allocator overhead appears in
  traces

## Correctness Gaps To Close

Add a CUDA unit or integration test where:

- `mat_a_q` capacity rows are greater than `offs[-1]`
- real `aten::_scaled_grouped_mm_v2` is used
- output and backward agree with bf16 `F.grouped_mm` within an expected FP8
  tolerance

Add a small multi-rank EP test for non-TBO rowwise FP8 that compares:

- routed output vs bf16 rowwise path
- shared expert output vs bf16 shared expert path
- gradients for input, router probabilities, and expert weights

Add a test that intentionally tries TBO plus FP8 and asserts the fail-closed
error. There is already a TBO rowwise test covering this shape; keep it as a
hard requirement until per-lane buffers are implemented.

Add a runtime assertion or typed wrapper that makes it impossible to pass
prequantized q/scales without also passing the matching high-precision shape
contract and offsets.

Add a compiler-specific test that asserts the current behavior:

- `RoutedExperts` with rowwise FP8 can sit inside a compiled module
- the rowwise FP8 expert body graph-breaks cleanly
- forward/backward still complete

Add a future test for the desired behavior once custom-op/fake-impl support is
available:

- AOTAutograd captures the FP8 expert backward without registering
  `OlmoMXFP8Tensor` as a fake buffer
- no DQ/Q pair appears between combine backward and down grouped-mm dgrad
- no DQ/Q pair appears between SwiGLU backward and up grouped-mm dgrad

## Future Architecture TODO

The next architecture-level cleanup is to make FP8 expert weight shadows an
explicit training artifact instead of something refreshed lazily from the bf16
parameter inside forward.

Current near-term behavior:

- the optimizer keeps the canonical main parameters
- model parameters stay bf16/high precision and receive bf16/high-precision
  gradients
- rowwise FP8 prequantized RHS buffers are refreshed after the optimizer copies
  main params back to model params
- the train module also explicitly calls `refresh_rowwise_fp8_cache()` on
  `model_parts` immediately after `optim.step()`, so post-step refresh does not
  depend on optimizer-side Parameter attributes surviving wrapping
- the same buffers are populated after initial weight initialization, before any
  model forward
- model forward/backward must only consume these buffers; it must not lazily
  refresh or quantize expert weights
- routed/shared expert-owned RHS buffers set `mat_b_version=-1`; staleness is
  owned by the module-level `_version` checks, not by re-checking transient
  transpose views in the grouped-mm helper
- forward and dgrad consume those cached q/scales; Wgrad stays as 2 global DQ
  kernels plus bf16 `grouped_mm`

Profiler interpretation:

- `moe_rowwise_fp8_param_refresh_routed_weight_prequant` and
  `moe_rowwise_fp8_param_refresh_shared_weight_prequant` are parameter-update
  refresh ranges. They should appear under initialization/checkpoint load or
  optimizer model-param sync, not inside `fwd_mb*`, `bwd_mb*`, routed expert
  forward, or shared expert forward.
- The old ambiguous range name `moe_rowwise_fp8_refresh_shared_weight_prequant`
  should not appear anymore. If it does, that profile came from an older build.
- Seeing the param-refresh ranges in an end-to-end training-step profile is
  expected when the profiler includes `optim_step()`, because refresh is now part
  of the parameter update contract.

Future design questions:

- Can expert weights have persistent FP8 q/scales shadows owned by the optimizer
  or MoE block and refreshed only after optimizer step?
- Can these shadows be synchronized/prewarmed together with EP symmetric
  buffers so no weight Q appears in the profiled forward?
- Can the bf16 model parameter be removed from the hot compute path while still
  satisfying PyTorch parameter, autograd, DDP bucket, and optimizer contracts?
- Should Wgrad write directly into the final bf16/fp32 grad buffer used for grad
  reduction, or should it continue to return normal parameter grads?

This is a major optimizer/DDP/autograd integration project. It is separate from
the now-rejected natural-layout MXFP8 Wgrad kernel work. For now, keep Wgrad on
DQ + bf16 grouped-mm and focus on explicit post-optimizer cache refresh plus
removing unnecessary forward-time quantization.

## Recommended Design Cleanup

Introduce a small `RowwiseFP8Payload` or similarly named object for the EP
payload:

```python
@dataclass(frozen=True)
class RowwiseFP8Payload:
    hp_shape: tuple[int, int]
    q: torch.Tensor
    scales: torch.Tensor
    block_size: int
    capacity_rows: int
```

Then pass that object to routed experts instead of passing `x` plus two optional
side-channel tensors. The high-precision-shaped tensor can remain as a cheap
autograd edge, but the API should make it impossible to accidentally consume it
as real activation data.

Unify shared and routed FP8 cache ownership. Both paths maintain similar
prequantized RHS and transposed-RHS caches. A common helper would make future
cache invalidation and version checks less error-prone.

Move exact runtime capability checks into `scaled_grouped_mm_q()` or a helper
that checks the actual aten op and the expected FP8 dtypes. Config validation
should remain cheap, but the first real use should fail with a precise message.

Keep TBO disabled until q/scale buffers are lane-scoped. For TBO, every in-flight
lane needs independent dispatch q/scales and combine q/scales, and the symmetric
buffer prewarm code must size and allocate those lane-specific buffers.

## Verdict

For "make FP8 work with EP without TBO", the path is now good enough to keep
debugging and profiling. It runs, the immediate refactor bug is fixed, the
backward FP8 edges avoid the worst DQ/Q hop, and the capacity-sized bf16 mirror
buffers have been removed from the FP8 communication path.

For production, I would want the payload contract cleaned up, real-GPU numeric
tests added, direct capacity-tail coverage for `scaled_grouped_mm_q()`, and
profiling-driven work on q/scale communication fusion. The implementation is
promising, but still young.
