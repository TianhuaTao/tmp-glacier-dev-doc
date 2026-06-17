# PP Dry-Run Acceleration Plan

Date: 2026-06-15

Status: Active design / implementation note

## Problem

Large MoE runs with pipeline parallelism can spend many minutes in the initial
forward/backward dry run. The dataloader already provides mock tokens, but the
training module still executes the full PP schedule with the full configured
number of pipeline microbatches. With large `PP_DIM`, interleaved virtual stages,
and `torch.compile`, the first compile and warmup of later stages is gated by
real upstream PP activation flow, so startup wall time looks close to a
stage-by-stage cascade.

## Constraints

- Rowwise EP no-sync lifetime buffers must be sized from the real training PP
  schedule, not from a shortened dry-run schedule.
- The dry run still needs to exercise model forward/backward, DDP gradient
  plumbing, optimizer-owned gradients, MoE `post_batch(dry_run=True)`, and
  `dry_run_done` freeze behavior.
- The per-microbatch tensor shape should remain the same as training, otherwise
  compile and memory behavior drift from the real first step.
- A true PP smoke is still valuable because synthetic boundary tensors would not
  test P2P ordering, receive-buffer shape checks, or scalar loss flow.

## Implemented Plan

1. Build the normal training `PipelineSchedule` in `on_attach()` using the full
   training microbatch count.
2. Compute rowwise lifetime lease high-water from that full schedule and prewarm
   symmetric buffers before dry run.
3. Use independent local-stage PP dry run by default. Each local stage runs the
   full configured PP microbatch count with the real per-microbatch shape, but
   does not wait for upstream P2P traffic:
   - first stages consume mock token IDs from the dataloader;
   - non-first stages consume synthetic hidden-state tensors shaped like the
     normal PP activation payload;
   - non-last stages receive synthetic output gradients for local backward;
   - last stages compute the LM loss from synthetic hidden states and mock
     labels.
4. In independent mode, call the normal local stage `forward_one_chunk()` and
   `backward_one_chunk()` methods so DDP gradient plumbing, autograd, compile,
   optimizer-owned gradients, and MoE `post_batch(dry_run=True)` are still
   exercised.
5. Clear stage runtime dictionaries after each independent local stage warmup so
   the first real PP step starts from a clean schedule state.
6. Keep full real-PP dry run available for validating P2P ordering and schedule
   behavior. Keep reduced true-PP dry run available only as an explicit
   diagnostic mode, not as the default startup tradeoff.

The full training schedule remains the source of truth for buffer sizing. The
default dry run must not shrink the training batch or microbatch count as a
performance tradeoff; it accelerates startup by making each PP stage warm itself
up independently.

## Controls

- `OLMO_PP_DRY_RUN_MODE=independent` is the default. It runs full-count local
  fake-boundary warmup for each local PP stage.
- `OLMO_PP_DRY_RUN_MODE=full` or `true_pp` uses the real PP schedule, real P2P,
  and the full training microbatch count.
- `OLMO_PP_DRY_RUN_MODE=reduced_true_pp` uses the real PP schedule and real P2P,
  but reduces the dry-run microbatch count for debugging only.
- In `reduced_true_pp` mode, `OLMO_PP_DRY_RUN_MICROBATCHES=<N>` overrides the
  reduced dry-run microbatch count.
- In `reduced_true_pp` mode, `OLMO_PP_DRY_RUN_MICROBATCHES=0` disables the
  reduction and is equivalent to `OLMO_PP_DRY_RUN_MODE=full`.

## Tradeoff

The independent design is a local compile/autograd/gradient warmup, not a P2P
transport test. Use `full` while validating schedule ordering, receive-buffer
metadata, NCCL/NCCL-RMA transport behavior, or first-step gradient stability.

## 2026-06-16 Gradient Norm Investigation

After enabling full-count independent PP dry run, the first optimizer step in
`OLMoE3-dev-260614-s001.py` initially produced an invalid total grad norm around
`6.1e6`. This was not caused by independent warmup: a full real-PP dry run
reproduced the same million-scale routed-expert FP8 gradients.

The useful diagnostic was `OLMO_ROWWISE_FP8_DISPATCH_INIT_OUT=1`, which forced
rowwise FP8 dispatch outputs to zero/fill before the dispatch kernel wrote valid
route rows. With that diagnostic enabled, the same 8-GPU run produced a sane
total grad norm around `5.3`, and routed expert weights dropped back to normal
sub-unit local norms. That proved the bug was stale/unwritten capacity rows in
rowwise FP8 dispatch buffers being consumed by padded expert compute/wgrad.

Initial correctness fix:

- Keep independent PP dry run as the default full-count warmup.
- Make rowwise FP8 dispatch callers that pass capacity-shaped buffers
  optionally able to neutralize unwritten rows with `zero_unwritten=True`.
- Fix PP loss normalization to mirror the non-PP path by DP-normalizing the
  scalar token count before passing it as `loss_div_factor`.

Follow-up performance decision:

- Do not rely on full capacity-buffer zeroing in the hot FP8 path.
- Keep communication buffers capacity-sized, but pass real, unpadded local
  expert splits/offsets into rowwise FP8 expert compute. This restores the
  original invariant that unwritten capacity rows can exist as long as grouped
  expert matmuls and wgrads do not include those rows in their offsets.
- Keep `OLMO_ROWWISE_FP8_DISPATCH_INIT_OUT=1` and the `zero_unwritten` hook as
  diagnostics/regression aids, not as the normal correctness mechanism.

Canonical note: `dev_notes/fp8/rowwise_ep/unwritten_capacity_rows.md`.

Verification:

- `OLMO_PP_DRY_RUN_MODE=independent` 8-GPU one-step run completed with
  `optim/total grad norm=5.346`.
- After the PP loss divisor fix, the same run completed with
  `optim/total grad norm=5.345`.
- After switching rowwise FP8 to real expert offsets and removing hot-path
  dispatch zeroing, the same run completed with `optim/total grad norm=5.414`.
- The same no-zeroing real-offset check with `rowwise_fp8.fused_autograd=false`
  completed with `optim/total grad norm=5.413`.
