# Rowwise FP8 Fused Autograd

Goal: make the rowwise FP8 routed MoE core appear as one large autograd node:

```
dispatch -> up/gate grouped mm -> swiglu -> down grouped mm -> combine
```

The fused node takes bf16 token input and returns bf16 token output. Internally it still uses the rowwise FP8 communication buffers and prequantized MXFP8 expert weights.

## First Implementation

- Code entry: `olmo_core.nn.moe.v2.comm._RowwiseFP8DispatchExpertsCombineAutograd`.
- Default path: enabled for rowwise FP8 via `MoERowwiseFP8Config.fused_autograd=True`.
- Default memory mode: `MoERowwiseFP8Config.fused_autograd_recompute_swiglu=True`.
- Baseline fallback: set `MoERowwiseFP8Config(fused_autograd=False)` to keep the old separate dispatch, routed expert, and combine autograd nodes.
- Scope: rowwise FP8 only. BF16 rowwise and non-rowwise paths are intentionally left alone.

Forward:

1. Quantizing rowwise dispatch writes bf16 `source_input` into `dispatch_out_q/scales`.
2. Up/gate grouped mm consumes `dispatch_out_q/scales` as prequantized LHS and cached FP8 expert weights as RHS.
3. `swiglu_quantize_rows_to_mxfp8` produces bf16 `h` plus `h_q/scales` for forward down projection.
4. Down grouped mm consumes `h_q/scales` as prequantized LHS.
5. The down output is quantized into `combine_in_q/scales`.
6. Rowwise combine returns bf16 output and optionally saves gathered FP8 routes for router-prob gradients.
7. In recompute mode, save `up_gate` as FP8 q/scales and do not save `h_q/scales` for backward.

Backward:

1. Compute `grad_probs` from saved gathered FP8 combine routes if router weights need gradients.
2. Weight `grad_out` by route probabilities, then rowwise-dispatch it into `combine_in_q/scales`.
3. Down dgrad uses `combine_in_q/scales` with the cached transposed down RHS.
4. Down wgrad dequantizes `combine_in_q/scales`, restores bf16 `up_gate` from saved FP8 q/scales, and recomputes bf16 `h = swiglu(up_gate)`.
5. SwiGLU backward reuses the restored bf16 `up_gate`, produces bf16 `grad_up_gate`, then uses fused grouped Q+scale-swizzle for up/gate dgrad.
6. Up dgrad uses quantized `grad_up_gate` with pre-blocked LHS scales and the cached transposed up/gate RHS.
7. Up wgrad uses bf16 `grad_up_gate` directly and dequantizes saved `dispatch_out_q/scales`.
8. Dispatch backward quantizes `grad_dispatch` back into `dispatch_out_q/scales`, then rowwise-combines it to bf16 upstream grad.

## Saved State

In default recompute mode this fused node saves:

- route maps and route probabilities
- optional gathered combine routes for `grad_probs`
- `up_gate_q/scales` for SwiGLU backward and bf16 SwiGLU output recompute
- dispatched input `dispatch_out_q/scales` for up/gate wgrad
- grouped-mm offsets

Set `fused_autograd_recompute_swiglu=False` to use the baseline save pattern, which saves bf16 `up_gate` and FP8 `h_q/scales`. The default path instead saves FP8 `up_gate_q/scales`, drops `h_q/scales`, and recomputes bf16 `h` during backward. This changes the down wgrad RHS from "forward `swiglu` -> quantize -> save -> dequantize" to "restore `up_gate` -> recompute bf16 `swiglu`".

## Backward Hot Spots

The fused node's Python `backward()` is not one large compiled graph. It calls compiled/opaque kernels for the grouped mm, MXFP8 Q/DQ, and rowwise comm pieces, but Python glue and plain torch elementwise expressions still show up around them.

Known hot spots:

- SwiGLU backward has large fp32 casts and elementwise multiplies. Keep this in a small `torch.compile(..., fullgraph=True)` helper so the elementwise chain is fused instead of appearing as many eager `aten::to` and `aten::mul` ops.
- Combine backward currently materializes `weighted_flat = grad_out[:, None, :] * probs[:, :, None]` before quantizing/dispatching it. This is a large `[tokens, top_k, hidden]` tensor. The better next kernel is a fused "weighted rowwise dispatch put scaled" that reads `grad_out` and `probs` separately and writes FP8 q/scales directly.
- Wgrad still dequantizes saved FP8 activations to bf16 before `grouped_mm` wgrad. The fused node does not dequantize `grad_up_gate` for up/gate wgrad; it uses the bf16 SwiGLU gradient directly. For up/gate dgrad, it uses fused grouped Q+scale-swizzle so the grouped-mm wrapper can skip the separate LHS scale swizzle.

## Why This Shape

The separate nodes make buffer ownership span several Python/autograd boundaries. A fused node lets us order destructive buffer reuse explicitly:

- read saved dispatch FP8 before overwriting it with dispatch grad
- read saved combine/down grad FP8 before reusing the combine buffer
- release the dispatch lifetime lease at the end of the fused backward

This is also a better base for later recompute work because the fused backward controls where `up_gate`, `h`, and the communication buffers are materialized.
