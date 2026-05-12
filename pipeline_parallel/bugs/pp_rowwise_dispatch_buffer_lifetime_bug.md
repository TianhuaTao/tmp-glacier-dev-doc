# PP Rowwise Dispatch Buffer Lifetime Bug

Date: 2026-05-09

Status: historical bug / fix note.

Canonical design note:
[Rowwise symmetric buffer lifetime leases](../../expert_parallel/nvshmem/symmetric_buffer_lifetime_leases.md).

## Summary

`PP + EP no-sync rowwise + reusable symmetric dispatch buffers` can compute
incorrect routed expert Wgrad.

This is not only an FP8-only parameter issue. BF16 rowwise grouped-mm can also
save a `dispatch_out` buffer by reference for Wgrad, then see that buffer
changed before backward reaches the Wgrad calculation.

The FP8 path exposed the bug more violently because stale q/scales can
dequantize to enormous values and produce `inf` grad norm. BF16 stale data can
remain finite and activation-like, so loss may look normal even though expert
Wgrad is mathematically wrong.

## Evidence

Ad hoc BF16 debug was added behind:

```bash
export OLMO_GROUPED_MM_DEBUG_SAVED_MATA=1
export OLMO_GROUPED_MM_DEBUG_SAVED_MATA_MODE=full
```

Observed in BF16 mode with PP enabled:

```text
[OLMO_GROUPED_MM_DEBUG_SAVED_MATA] | rank=1 local_rank=1 | backward_CHANGED | seq=7 | mode=full | changed=245170774/335544320 | max_abs_diff=8.156250e+00 | ref_max_abs=5.656250e+00 | current_max_abs=5.781250e+00 | mat_a_shape=(81920, 4096) | mat_a_dtype=torch.bfloat16 | mat_a_ptr_fwd=46443530752 | mat_a_ptr_bwd=46443530752 | mat_a_offset_fwd=0 | mat_a_offset_bwd=0 | mat_a_version_fwd=0 | mat_a_version_bwd=0 | mat_b_shape=(8, 4096, 8192) | input_grad_out_ptr=46443530752
```

Important fields:

- `changed=245170774/335544320`: most saved BF16 activation elements changed
  before Wgrad.
- `mat_a_ptr_fwd == mat_a_ptr_bwd == input_grad_out_ptr`: the saved Wgrad LHS
  and the dgrad output buffer are the same symmetric `dispatch_out` storage.
- `mat_a_version_fwd=0`, `mat_a_version_bwd=0`: mutation happens through custom
  symmetric-memory writes / detached buffers outside normal autograd version
  tracking.

## Current Mechanics

BF16 rowwise no-sync path:

- `_DispatchRowwiseAutograd.forward()` writes into `buffers.dispatch_out` and
  returns that same tensor.
- `RoutedExperts.forward()` passes that tensor into the up/gate grouped-mm.
- `grouped_mm()` stores `mat_a` on the autograd context for Wgrad by reference.
- The same `buffers.dispatch_out.detach()` is also passed as
  `up_proj_input_grad_out`, so dgrad writes back into the dispatch buffer.

The grouped-mm wrapper computes Wgrad before dgrad within a single backward, so
the observed corruption is not caused by that same grouped-mm call writing dgrad
before Wgrad. The buffer was already changed by the time grouped-mm backward
started. The exact writer still needs to be pinned down, but it is a lifetime
violation around the reusable rowwise symmetric dispatch buffer.

FP8 rowwise path:

- `_DispatchRowwiseFP8Autograd.forward()` returns a fake logical BF16-shaped
  tensor with scalar storage.
- The real payload is side-channel `dispatch_out_q` plus
  `dispatch_out_scales`.
- Routed up/gate consumes those q/scales through
  `ScaledGroupedMMPrequantizedLHS`.
- Wgrad reconstructs `mat_a` from saved q/scales.

The temporary FP8-only workaround cloned routed dispatch q/scales before Wgrad.
That workaround has been removed after adding autograd-owned leases; borrowed
dispatch q/scales must now have a valid lifetime owner.

## Scope

Known affected:

- PP enabled.
- EP no-sync rowwise path.
- Routed up/gate grouped-mm Wgrad reading reusable dispatch output.
- BF16 and FP8 can both be affected.

Not proven affected:

- PP without EP no-sync rowwise.
- EP sync paths that use normal autograd-owned activations.
- TBO paths with enough lifetime slots, though this should be verified with the
  same debug check.
- Non-PP runs where backward happens before the buffer is reused.

## Why BF16 Loss Can Still Look Good

Stale BF16 data can remain finite and drawn from a similar activation
distribution. This creates wrong expert Wgrad, but it may behave like extra
gradient noise rather than an immediate NaN.

Stale FP8 q/scales are more dangerous because scale bytes can correspond to a
very different exponent. The observed FP8-only failure had routed up/gate Wgrad
with `max_abs ~= 5e32`, producing `inf` total grad norm.

## Historical Debug Evidence

The BF16 saved `mat_a` and FP8 borrowed-q/scales mutation checks were temporary
instrumentation used to prove the lifetime bug. They have now been removed from
the hot kernels after the lease path stabilized.

The temporary FP8 grad magnitude / nonfinite diagnostics used during this
investigation have also been removed from `FP8WeightStore` and
`MoEFusedV2Optimizer`; keeping them in the hot path caused sync-debug warnings
from CUDA scalar checks.

## Fix Direction

Implemented fix direction:

- Make rowwise dispatch payload storage lifetime-safe for PP.
- Do this with autograd-owned leases rather than schedule-derived slot counts.
- Apply this to both:
  - BF16 `dispatch_out`
  - FP8 `dispatch_out_q` / `dispatch_out_scales`

This is the right long-term fix because it preserves the activation-memory
savings without relying on Wgrad clones.

## Leased Symmetric Dispatch Payloads

The implemented direction is a small symmetric-memory lease pool. A forward
acquire returns a dispatch payload slot and stores the lease object on the
rowwise dispatch autograd context. The slot is not reusable until dispatch
backward has consumed the routed-expert dgrad and releases the lease.

The BF16 lifetime is:

```text
dispatch forward acquire
  -> rowwise_dispatch_put writes dispatch_out
  -> routed up/gate grouped-mm saves dispatch_out as Wgrad LHS
  -> grouped-mm backward reads dispatch_out for Wgrad
  -> grouped-mm dgrad writes grad_out into dispatch_out
  -> dispatch backward consumes dispatch_out and releases lease
```

The FP8 lifetime is analogous, but the lease owns two tensors:

```text
dispatch_out_q
dispatch_out_scales
```

This design deliberately uses autograd as the lifetime oracle. It avoids
coupling the buffer allocator to a specific PP schedule or trying to predict the
number of warmup forwards before the first backward.

## Lease vs PP Schedule High-Water

There are two separate problems:

1. **Sizing:** how many payload slots must exist before the pipeline schedule
   starts?
2. **Lifetime:** which specific slots are still owned by forwards whose
   backwards have not consumed them yet?

The PP schedule-derived high-water solves only sizing. It prevents dynamic
symmetric-memory allocation/rendezvous from happening inside the PP dry run,
where ranks are intentionally at different points in the schedule and a new
symmetric allocation can hang.

The lease system solves lifetime. A forward acquires a slot, the custom autograd
context stores the non-tensor lease object, and backward releases it after the
payload has been consumed. This means the MoE communication code does not need
to know PP stage IDs, microbatch IDs, virtual-stage placement, TBO lane order,
or forward-pull-ahead details.

Without leases, a schedule high-water of `N` would only give us `N` buffers; it
would not tell the allocator which one is safe to reuse. We could build a
schedule-indexed slot allocator, but that would couple rowwise EP internals to
PP scheduling internals and would need separate handling for checkpointing,
TBO, eval, and future schedules. The current design uses PP schedule metadata
only to prewarm enough slots, then uses autograd to own real lifetimes.

Current high-water calculation:

- During `MoEV2TransformerTrainModule.on_attach()`, after the local
  `PipelineSchedule` has been constructed, the train module walks
  `schedule_impl.pipeline_order[rank]`.
- For each local stage, it increments outstanding count on `FORWARD` and
  decrements on `FULL_BACKWARD`.
- The maximum outstanding count for any local stage becomes
  `rowwise_lifetime_lease_slots` for blocks that actually use lifetime leases.
- If `OLMO_MOE_ROWWISE_LIFETIME_LEASE_SLOTS` or the older
  `OLMO_MOE_ROWWISE_DISPATCH_OUT_LEASE_SLOTS` is set, that env value overrides
  the schedule-derived count.
- Non-PP keeps the lean default of one lifetime slot for non-checkpointed
  rowwise blocks.

The high-water is intentionally per-stage, not a global sum across local stages,
because each MoE block has its own lease pool. The slot pressure that matters is
the maximum number of in-flight forwards for one block/stage before its matching
backwards release their leases.

If a block is recomputed, PP high-water should not multiply the rowwise dispatch
payload storage for that block. Recomputed blocks force scratch mode, so the
shared scratch slot count controls resident dispatch q/scales instead.

Compile friendliness:

- Lease acquire/prewarm/free-list code stays in Python and is wrapped with
  `torch.compiler.disable`.
- Compiled code only sees ordinary tensor arguments.
- The lease object is passed as a non-tensor custom-autograd argument and stored
  on `ctx`, like the existing process-group metadata.

Checkpoint recompute policy:

- With non-reentrant checkpointing, the original checkpointed forward should not
  hold rowwise lifetime leases either: its saved tensors are discarded and the
  backward path rematerializes the needed payloads.
- Rowwise lifetime leases are acquired only when all three conditions are true:
  grad is enabled, the forward is not marked as activation checkpointing, and
  the block is not setup-forced into scratch mode.
- In checkpointed forwards, `dispatch_out` still needs symmetric storage because
  it is the PUT destination, but optional `combine_out` and `combine_gather`
  symmetric staging are disabled so they fall back to temporary tensors instead
  of resident pools.
- The `torch.compile` checkpoint path may use `noop_context_fn`, so original
  checkpointed forwards are not always identifiable from Python checkpoint
  context alone. The model now marks checkpointed blocks during setup with
  `_ep_no_sync_force_scratch_lifetime_buffers`, and the rowwise path honors that
  flag. Compile should therefore keep the recompute scratch policy instead of
  falling back to conservative leases.
- When all local PP model parts are recomputed, the train module passes one
  `_NoSyncSymmSharedPool` through `apply_ep()` so those local stages use one
  transient scratch set per rank when `ep_no_sync_shared_slots=1`.

Prewarm/freeze policy:

- The pools can prewarm a configurable number of slots through
  `OLMO_MOE_ROWWISE_LIFETIME_LEASE_SLOTS`. The older
  `OLMO_MOE_ROWWISE_DISPATCH_OUT_LEASE_SLOTS` remains accepted as a fallback.
- If the env knob is unset, non-PP prewarms one lifetime slot for
  non-checkpointed rowwise blocks. PP computes the needed slot high-water from
  the pipeline schedule during `on_attach()` and prewarms that many slots before
  dry run.
- Before the trainer sets `dry_run_done=True`, the pool may still grow if the
  prewarmed count is too small.
- After dry run, the pool freezes on first acquire. If the real step needs more
  live slots than dry run observed, it errors instead of silently allocating more
  symmetric memory during training.
- Dynamic symmetric-memory rendezvous during a PP schedule is risky. The
  schedule-derived prewarm is the default path; the env knob is now mainly an
  override for experiments.

Current lease matrix:

- Lease BF16 rowwise `dispatch_out` when the block is not recomputed.
- Lease FP8 rowwise `dispatch_out_q/scales` when the block is not recomputed.
- Lease BF16 rowwise `combine_out` when the symmetric combine-output path is
  enabled and the block is not recomputed. The combine autograd context releases
  it when downstream backward reaches the combine output.
- Lease BF16 rowwise `combine_gather` when symmetric gather storage is used for
  router-prob gradients and the block is not recomputed. The combine autograd
  context releases it after computing `grad_probs`.
- The earlier FP8 Wgrad clone knob has been removed. Leased FP8 dispatch
  q/scales are saved by reference, so the lease is now the correctness boundary.

Still scratch/static:

- `dispatch_in` and route metadata are scratch for the communication kernels.
- `combine_in` is more subtle: forward content is scratch after combine forward,
  but the same storage is later reused as a backward grad destination that is
  returned to routed-expert backward. It should get a separate design if we see
  an actual lifetime race there.
- FP8 `combine_in_q/scales` follow the same pattern as BF16 `combine_in`:
  forward payload is not read by combine backward, while backward writes the
  grad payload into the same logical storage. They can live in the shared
  scratch pool.

Debugging note:

- `dispatch_out` is capacity-sized, while `grouped_mm` only consumes the packed
  prefix ending at `offs[-1]`. Rows after that are padding/scratch. Full-buffer
  snapshots can therefore report many exact-value changes in unused rows even
  when Wgrad is safe.
- This matters for any future mutation debugger: compare only rows consumed by
  grouped-mm (`offs[-1]`) before treating a full-capacity diff as corruption.

Later scope:

- Revisit `combine_in` / FP8 `combine_in_q/scales` if PP scheduling can overlap
  their backward-produced grad payload with a later forward writer.
- Add a delayed-backward regression/smoke test that does not require a full PP
  train launch.

## Next Steps

1. Validate `combine_out` and `combine_gather` leases in a PP run with router
   probability gradients enabled.
2. Add a small regression/smoke test that intentionally delays backward across
   multiple forwards and asserts saved lease payloads stay unchanged.
