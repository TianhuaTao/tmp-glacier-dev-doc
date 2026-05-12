# Interleaved 1F1B Pipeline Runtime Notes

Date: 2026-05-12

## Scope

This note documents OLMo-core's current custom interleaved 1F1B pipeline
runtime. It is about `PipelineScheduleType.custom_interleaved_1F1B`, not
PyTorch's stock `Interleaved1F1B` schedule.

The main code paths are:

- `OLMo-core/src/olmo_core/distributed/parallel/pipeline_parallel.py`
- `OLMo-core/src/olmo_core/train/train_module/transformer/config.py`
- `OLMo-core/src/olmo_core/train/train_module/transformer/pipeline/pipeline_schedule.py`
- `OLMo-core/src/olmo_core/train/train_module/transformer/pipeline/pipeline_stage.py`
- `OLMo-core/src/olmo_core/train/train_module/transformer/moe_train_module.py`

## Current Role

The custom interleaved schedule is the production-ish MoE PP schedule for the
loop placement:

```text
stage: S0 S1 S2 S3 S4 S5 S6 S7
rank:  R0 R1 R2 R3 R0 R1 R2 R3
```

It is the base class for the current 1F1B-V prototype. 1F1B-V reuses most of
the runtime machinery, but changes placement and some P2P overlap rules:

```text
custom_interleaved_1F1B:
  placement_style = "loop"
  schedule source = "interleaved_1f1b_loop"

custom_1F1B_V:
  placement_style = "v"
  schedule source = generated/optimized V schedule
```

`PipelineParallelConfig.infer_style()` enforces this split. A config using
`custom_interleaved_1F1B` must use `PipelineSplitStyle.loop`; a config using
`custom_1F1B_V` must use `PipelineSplitStyle.v`.

## Stage Splitting And Placement

`TransformerPipelineParallelConfig.get_split_points()` defaults to two virtual
stages per PP rank for multi-stage schedules. For `pp_size = p`, the default
custom interleaved case has `2p` stages.

`TransformerPipelineParallelConfig.split_model()` deep-copies the model once per
local virtual stage, drops layers outside that stage's contiguous layer range,
and removes embeddings from non-first stages and the LM head from non-last
stages. With the custom stage implementation enabled, each local chunk is
wrapped in `CustomPipelineStage`.

For loop placement, rank `r` owns:

```text
S(r), S(r + pp_size)
```

The code path is:

```text
PipelineParallelConfig.stage_ids_this_rank()
  -> TransformerPipelineParallelConfig.split_model()
  -> CustomPipelineStage(...)
```

The stage-to-rank map used by the schedule and P2P runtime is:

```python
stage_index_to_group_rank[stage] = stage % pp_size
```

from `generate_stage_to_rank_mapping(..., style="loop")`.

## Schedule Shape

`CustomScheduleInterleaved1F1B` currently assumes exactly two local stages:

```text
assert len(stages) == 2
n_local_stages = 2
```

`reset_n_microbatches(n)` computes:

```text
number_of_rounds       = max(1, n // pp_group_size)
microbatches_per_round = n // number_of_rounds
```

and requires `n % number_of_rounds == 0`. This is a real constraint: not every
arbitrary number of pipeline microbatches is accepted.

For one PP rank, `_calculate_single_rank_operations(rank)` divides the local
timeline into:

- warmup forwards
- steady 1F1B forward/backward pairs
- cooldown backwards

The warmup length increases by two slots per hop away from the last PP rank:

```text
warmup_ops =
  (n_local_stages - 1) * microbatches_per_round
  + 2 * ((pp_group_size - 1) - rank)
```

and is capped at `n_microbatches * n_local_stages`.

The active virtual stage alternates by round:

```python
forward_stage = ((step // microbatches_per_round) % 2) * pp_size + rank
backward_stage = (1 - ((step - warmup_ops) // microbatches_per_round) % 2) * pp_size + rank
```

The low-level rank operation builder emits:

```text
FORWARD
FULL_BACKWARD
FULL_BACKWARD_CONT
```

`FULL_BACKWARD_CONT` is a schedule placeholder for the second half of backward.
It does not run model computation. The runtime uses it for timeline alignment
and activation-lifetime accounting.

## Runtime Step

`PipelineSchedule.step()` is the outer wrapper. For custom schedules it passes
whole-batch tensors into `CustomScheduleInterleaved1F1B.step()`, which splits
the batch into pipeline microbatches.

The custom splitter is intentionally narrow. It supports:

- zero or one positional input tensor
- `labels`
- `loss_div_factor`
- `ignore_index`
- `loss_reduction`
- `z_loss_multiplier`
- `return_logits`

Unexpected kwargs raise. This keeps the schedule honest but means new model
forward kwargs need explicit splitter support.

Before each run, every `CustomPipelineStage` receives runtime shape metadata:

```text
global batch size
microbatch size
sequence length
P2P hidden-state dtype/shape
```

P2P hidden states are currently expected to be BF16 tensors shaped:

```text
(micro_batch_size, sequence_length, d_model)
```

The schedule reruns this preparation every step because training and eval can
use different batch shapes.

## P2P Transport

The schedule supports two custom P2P backends:

```text
nccl
    torch.distributed batch_isend_irecv on the PP group or a dedicated PP P2P group

nccl_rma
    experimental NCCL PutSignal/WaitSignal transport through NCCLRMAPipelineP2PTransport
```

`p2p_use_separate_group=True` builds a dedicated NCCL process group with the
same global rank order as the PP group. `CustomPipelineStage` checks that the
P2P group has identical rank order and size before using it.

Local adjacent virtual stages skip P2P entirely. For example, when a stage's
next logical stage is also on the same PP rank, forward activations are handed
off through local dictionaries instead of `isend/irecv`:

```text
set_local_forward_input()
set_local_backward_grad()
```

Remote P2P is keyed by transfer kind, source stage, destination stage, and
microbatch:

```text
("F", src_stage, dst_stage, mb)
("B", src_stage, dst_stage, mb)
```

The schedule launches the sends produced by the current local action and also
looks at neighboring ranks' action at the same timestep to post matching
receives.

## P2P Overlap Rules

For loop interleaved 1F1B, P2P overlap is enabled:

```text
enable_p2p_overlap = True
p2p_overlap_kinds = {"F", "B"}
p2p_overlap_ops = {"F_SEND", "F_RECV", "B_SEND", "B_RECV"}
max_p2p_overlap_steps = 1
```

The runtime does not blindly wait for every P2P op after launch. It keeps
pending handles by transfer key and waits only when the next local compute
needs that input.

There are two important guardrails:

- Before the first backward, the schedule waits immediately. This avoids warmup
  ordering surprises before the stable 1F1B phase.
- `FULL_BACKWARD_CONT` does not advance the P2P overlap age counter because it
  is not real model work.

At the end of the schedule all remaining P2P handles are waited.

## Stage Forward/Backward Contract

`CustomPipelineStage.forward_one_chunk()` handles three cases:

- first stage: reads `input_ids` from the microbatch args
- middle stage: reads a received activation and sets `requires_grad_(True)`
- last stage: returns `LMOutputWithLoss`, stores detached losses for logging,
  and uses the scalar loss as the stage output for backward

Non-last stages must return a tensor hidden state.

`CustomPipelineStage.backward_one_chunk()` pops the forward cache, obtains the
incoming gradient from the next stage when needed, and calls the local
`stage_backward()` helper. The helper calls `torch.autograd.backward()` and
returns gradients with respect to the stage input so they can be sent to the
previous stage.

Forward-only mode skips backward compute but still pops `fwd_cache` entries so
the graph/cache does not stay resident.

## DP/DDP Interaction

Pipeline schedules run many local backwards before one training step is
complete. Gradient synchronization must therefore be suppressed for all but the
last backward of each local stage.

`CustomPipelineStage.backward_maybe_with_nosync()` handles supported wrappers:

- stock `DistributedDataParallel`
- OLMo `MultiGroupDistributedDataParallel`
- `torch.distributed._composable.replicate`
- FSDP module wrappers in non-MoE paths

For `MultiGroupDistributedDataParallel`, non-last stage backwards run under
`no_sync()`. The last backward runs normally. After the whole PP schedule
returns, `MoEV2TransformerTrainModule` calls `finalize_grad_reduce()` on each
model part. This is the point where missing MoE grads are zero-filled, all
bucket all-reduces are finished, and FP8 logical weight-store grads are synced.

The train module then calls optimizer step. `zero_grads()` uses:

```python
model.zero_grad(set_to_none=False)
```

so DDP bucket views remain bound across steps.

## Loss And Metric Flow

Only the final virtual stage computes `LMOutputWithLoss`. Non-final stages
return `None` for logging output.

After the schedule completes, `MoEV2TransformerTrainModule` walks all local
stage outputs, sums CE/Z losses from final-stage microbatches, and then calls
`reduce_send_recv()` to propagate scalar loss metrics in the PP completion
order.

For loop placement:

```text
final stage rank = pp_size - 1
completion order = pp_size - 1, ..., 0
```

For V placement:

```text
final stage rank = 0
completion order = 0, ..., pp_size - 1
```

## Debug Artifacts

`PipelineSchedule` can dump schedule plots/text artifacts. Unless disabled by
environment, rank 0 writes to:

```text
tmp/pp_schedules
```

or to `OLMO_PP_SCHEDULE_PLOT_DIR` if set. The text summary includes schedule
source, P2P overlap settings, activation peaks, bubble rate, and tick-exchange
statistics.

## Things To Be Careful About

- The loop interleaved implementation is hard-coded to two virtual stages per
  rank.
- The microbatch count has divisibility constraints through `number_of_rounds`.
- New forward kwargs need explicit splitter support.
- PP P2P receive buffers assume BF16 hidden-state tensors of shape
  `(mbsz, seqlen, d_model)`.
- `FULL_BACKWARD_CONT` is not compute. Treating it as real backward work will
  distort overlap and activation-lifetime reasoning.
- `custom_interleaved_1F1B` and `custom_1F1B_V` share machinery, but they are
  not the same placement. Do not use the loop placement note as the memory model
  for V placement.
