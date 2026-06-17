# Rowwise FP8 Unwritten Capacity Rows

Date: 2026-06-16

Status: Fix note / decision record.

## Summary

Rowwise EP dispatch buffers are capacity-sized. The rowwise PUT kernels only
write rows referenced by the route maps, so capacity tail rows can contain stale
data from a previous use of the symmetric buffer.

That is acceptable only under this invariant:

```text
physical communication buffers may be capacity-sized
but logical expert compute/wgrad offsets must cover only real dispatched rows
```

The old BF16 assumption was correct in spirit: downstream operations receive
split/offset metadata and should ignore rows outside the valid routed segments.
The rowwise FP8 bug was that the FP8 expert path violated that invariant by
passing padded local-expert offsets into grouped expert compute/wgrad. That made
the unwritten tail rows part of the final expert group's logical batch.

## Finding

The symptom appeared while validating independent PP dry-run startup. The first
optimizer step in `OLMoE3-dev-260614-s001.py` produced a million-scale total
gradient norm. A full true-PP dry run reproduced the same issue, so independent
dry-run was not the root cause.

Diagnostic:

```bash
OLMO_ROWWISE_FP8_DISPATCH_INIT_OUT=1
```

This forced the rowwise FP8 dispatch q/scales buffers to zero/fill before the
dispatch kernel wrote valid route rows. With that diagnostic enabled, the same
8-GPU run returned to a sane total grad norm around `5.3`. That proved stale
unwritten capacity rows were being consumed by FP8 expert math.

The zero/fill diagnostic was useful, but it is not the desired correctness
mechanism. Clearing whole capacity-sized q/scales buffers adds bandwidth cost to
the hot path and hides metadata mistakes.

## Why FP8 Was Exposed

The BF16 rowwise path already had comments and behavior based on the valid-row
invariant: reused capacity buffers may contain stale rows, but routed experts
consume rows described by split metadata.

The FP8 fused path is more sensitive because it reuses the quantized
`dispatch_out_q/scales` and `combine_in_q/scales` buffers directly in expert
forward and backward. In backward, up/gate wgrad dequantizes saved
`dispatch_out_q/scales`. If the grouped-mm offsets include padded capacity rows,
those stale quantized rows become legitimate wgrad inputs.

So the difference was not "FP8 requires unwritten rows to be zero." The
difference was:

```text
BF16 path: valid offsets kept tail rows unobserved
old FP8 path: padded offsets made tail rows observed by grouped wgrad
fixed FP8 path: real offsets keep tail rows unobserved again
```

## Decision

Do not zero capacity tails in the normal rowwise FP8 hot path.

Instead:

- keep rowwise communication buffers capacity-sized;
- compute both padded and real local-expert split vectors;
- for rowwise FP8, pass real, unpadded local-expert splits/offsets into expert
  compute and wgrad;
- keep `zero_unwritten` and `OLMO_ROWWISE_FP8_DISPATCH_INIT_OUT=1` only as
  diagnostics/regression aids.

The implementation point is `ep_no_sync_rowwise.py`: FP8 chooses
`batch_size_per_local_expert`, while BF16 keeps the existing padded split
behavior.

## Alignment Caveat

The fixed FP8 path does not require each expert's row count to be a multiple of
32. Expert groups can have arbitrary row counts, including zero-row groups, as
long as `offs` accurately describes the real grouped-mm intervals.

The relevant `32` constraints are feature/K-dimension constraints:

- MXFP8 `block_size=32` is a feature-dimension block size, so hidden/grouped-mm
  K dimensions must be divisible by 32.
- TransformerEngine's optional compact MXFP8 quant/dequant fast path currently
  only runs when the total row count is divisible by 128 and `K//32` is
  divisible by 4; otherwise the local wrappers fall back to Triton/Torch paths.
- The grouped MXFP8 scale-swizzle helper pads scale metadata internally into a
  per-group 128-row blocked layout. This is internal metadata padding, not a
  requirement to pad expert activation rows or include padded rows in expert
  offsets.

For routed experts, the practical hard requirement is:

```text
d_model % 32 == 0
expert_hidden_size % 32 == 0
```

Then the SwiGLU up/gate width `2 * expert_hidden_size` is also divisible by 32.

Forward/backward shape checklist:

| Path | MXFP8 tensor | Shape | Dimension requiring `% 32 == 0` |
| --- | --- | --- | --- |
| Up/gate forward LHS | dispatched activations | `[M, D]` | `D` |
| Up/gate forward RHS | `w_up_gate^T` as grouped RHS | `[E, D, 2H]` | `D` |
| SwiGLU/down LHS | hidden activation | `[M, H]` | `H` |
| Down forward RHS | `w_down` as grouped RHS | `[E, H, D]` | `H` |
| Combine payload | expert output | `[M, D]` | `D` |
| Down dgrad LHS | grad output | `[M, D]` | `D` |
| Down dgrad RHS | `w_down^T` | `[E, D, H]` | `D` |
| Up/gate dgrad LHS | grad up/gate | `[M, 2H]` | `2H` |
| Up/gate dgrad RHS | `w_up_gate` direction | `[E, 2H, D]` | `2H` |
| Saved up_gate recompute | two halves | `[M, H]` and `[M, H]` | `H` |

For grouped-mm RHS tensors, apply the rule to the operation's `K` dimension in
`[G, K, N]`. When a weight is cached transposed for dgrad, `K` changes: for
example down forward uses `K=H`, while down dgrad uses `K=D`.

## Verification

8-GPU `OLMoE3-dev-260614-s001.py`, independent PP dry-run, no hot-path
dispatch zeroing:

- default fused rowwise FP8 autograd completed one step with
  `optim/total grad norm=5.414`;
- `rowwise_fp8.fused_autograd=false` completed one step with
  `optim/total grad norm=5.413`.
- A single-GPU probe with expert row counts `[3, 0, 17, 5]` passed both
  `torch.nn.functional.grouped_mm` and the local `scaled_grouped_mm_q` MXFP8
  wrapper.

The diagnostic zero/fill path remains useful for proving that a future issue is
stale-capacity related, but a passing run should not depend on it.

## Code Pointers

- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/comm.py`
- `OLMo-core/src/olmo_core/kernels/symm_mem_vdev2d.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/routed_experts.py`

Related context:

- `dev_notes/pipeline_parallel/pp_dry_run_acceleration_plan.md`
- `dev_notes/fp8/rowwise_ep/fused_autograd.md`
- `dev_notes/expert_parallel/nvshmem/symmetric_buffer_lifetime_leases.md`
