# General 1F1B-V schedule problem

Date: 2026-05-03

Status: historical problem statement. This note captures the original
scheduling problem before the generic symbolic 1F1B-V generator and later
runtime overlap work landed. For current implementation status and tuning
results, start with `implementation_notes.md`.

## Goal

We want a general schedule generator for **1F1B-V** pipeline parallelism in OLMo-core.

The implementation should work for arbitrary physical pipeline size `p` and number of microbatches `m`, with exactly two virtual model chunks per physical pipeline rank.

The generated schedule must match the intended 1F1B-V paper/playground schedule shape, not just be a dependency-correct greedy schedule.

## Definitions

Use this notation:

```text
p = number of physical pipeline ranks
m = number of pipeline microbatches
S = number of virtual stages = 2p
```

Stages are numbered from `0` to `2p - 1`.

Microbatches may be displayed as 1-based in plots, but the code uses 0-based microbatch indices internally.

Each physical rank owns two virtual stages with V-shaped placement:

```python
rank_for_stage(stage_id, p) = min(stage_id, 2 * p - 1 - stage_id)
```

For `p = 5`:

```text
rank 0: stages 0, 9
rank 1: stages 1, 8
rank 2: stages 2, 7
rank 3: stages 3, 6
rank 4: stages 4, 5
```

The logical forward dependency path is:

```text
0F -> 1F -> 2F -> ... -> (2p - 1)F
```

The logical backward dependency path is:

```text
(2p - 1)B -> ... -> 2B -> 1B -> 0B
```

OLMo uses **unsplit backward**. There is no separate `B` and `W` computation exposed to the pipeline scheduler. In the schedule table, an unsplit backward is represented as two consecutive slots:

```text
stageBmb stageB_mb
```

The first slot is `FULL_BACKWARD`; the second slot is a required continuation slot, `FULL_BACKWARD_CONT`. The gradient for the previous stage is not available until the continuation slot completes.

This two-slot unsplit backward representation is central to the problem.

## Existing OLMo code

Relevant files:

```text
src/olmo_core/train/train_module/transformer/pipeline/pipeline_schedule.py
src/olmo_core/train/train_module/transformer/pipeline/pipeline_stage.py
src/olmo_core/distributed/parallel/pipeline_parallel.py
src/test/train/train_module/transformer/pipeline_schedule_test.py
```

Current schedule type:

```python
PipelineScheduleType.custom_1F1B_V
```

Current trigger in a training config:

```python
pp_config=TransformerPipelineParallelConfig(
    degree=PP_DIM,
    schedule=PipelineScheduleType.custom_1F1B_V,
    use_custom_stage_implementation=True,
    split_points=SPLIT_POINTS,
)
```

The old interleaved baseline remains:

```python
PipelineScheduleType.custom_interleaved_1F1B
```

## What is already implemented

The code already has:

- V-shaped stage-to-rank placement.
- Same-rank local handoff for the middle boundary, e.g. `S4 -> S5` when `p = 5`.
- Communication peer logic that does not assume monotonic rank order.
- A schedule plotter that can display 1-based microbatch IDs.
- A schedule validator checking:
  - every forward appears exactly once
  - every backward appears exactly once
  - every backward continuation appears exactly once
  - stage ownership matches placement
  - `B_` immediately follows `B`
  - forward dependencies are satisfied
  - backward dependencies are satisfied after the continuation slot

## What is not solved

The current general schedule generator is a greedy ready-queue baseline. It is dependency-correct but does **not** reproduce the paper/playground 1F1B-V schedule.

For `p = 5, m = 8`, we extracted the paper reference plot into text form and then hardcoded that exact table as a temporary reference path. This proves the runtime representation can express the desired schedule, but it is not a general solution.

The hardcoded path is only used for:

```text
p = 5
S = 10
m = 8
```

Everything else still goes through the wrong greedy baseline.

## Reference schedule for p=5, m=8

The extracted reference is stored in:

```text
tmp/ref_1f1bv_pp5_schedule.txt
tmp/ref_1f1bv_pp5_schedule.json
```

The current generated schedule comparison is stored in:

```text
tmp/compare_ref_vs_generated_1f1bv_pp5.txt
```

With the hardcoded PP=5/m=8 path, comparison now reports no mismatches.

Here is the compact reference schedule, with 0-based stage IDs and 1-based microbatch IDs:

```text
rank 0:
0F1 0F2 0F3 0F4 0F5 0F6
9F1 9B1 9B_1 9F2 9B2 9B_2 9F3 9B3 9B_3 9F4 9B4 9B_4
9F5 9B5 9B_5 0F7 0B1 0B_1
9F6 9B6 9B_6 0F8 0B2 0B_2
9F7 9B7 9B_7 0B3 0B_3
9F8 9B8 9B_8 0B4 0B_4
0B5 0B_5 0B6 0B_6 0B7 0B_7 0B8 0B_8

rank 1:
1F1 1F2 1F3 1F4 1F5 1F6
8F1 8F2 8B1 8B_1 8F3 8B2 8B_2 8F4 8B3 8B_3
8F5 8B4 8B_4 1B1 1B_1 1F7
8F6 8B5 8B_5 1B2 1B_2 1F8
8F7 8B6 8B_6 1B3 1B_3
8F8 8B7 8B_7 1B4 1B_4
8B8 8B_8 1B5 1B_5 1B6 1B_6 1B7 1B_7 1B8 1B_8

rank 2:
2F1 2F2 2F3 2F4
7F1 7F2 7F3 7F4 7B1 7B_1 2F5
7B2 7B_2 7B3 7B_3
7F5 2F6 2B1 2B_1 7B4 7B_4
7F6 2F7 2B2 2B_2 7B5 7B_5
7F7 2F8 2B3 2B_3 7B6 7B_6
7F8 2B4 2B_4 7B7 7B_7 2B5 2B_5
7B8 7B_8 2B6 2B_6 2B7 2B_7 2B8 2B_8

rank 3:
3F1 3F2 3F3
6F1 3F4 6F2 6F3 6F4
6B1 6B_1 3F5 6B2 6B_2
3B1 3B_1 6F5 6B3 6B_3
3F6 3B2 3B_2 6F6 6B4 6B_4
3F7 3B3 3B_3 6F7 6B5 6B_5
3F8 3B4 3B_4 6F8 6B6 6B_6
3B5 3B_5 6B7 6B_7 3B6 3B_6 6B8 6B_8 3B7 3B_7 3B8 3B_8

rank 4:
4F1 5F1 4F2 5F2 4F3 5F3 4F4 5F4
5B1 5B_1 4B1 4B_1
4F5 5F5 5B2 5B_2 4B2 4B_2
4F6 5F6 5B3 5B_3 4B3 4B_3
4F7 5F7 5B4 5B_4 4B4 4B_4
4F8 5F8 5B5 5B_5 4B5 4B_5
5B6 5B_6 4B6 4B_6
5B7 5B_7 4B7 4B_7
5B8 5B_8 4B8 4B_8
```

The full slotted table, including bubbles, is in `tmp/ref_1f1bv_pp5_schedule.txt`.

## Important observed constraints

These examples were useful for identifying wrong schedules:

1. On rank 4 for `p = 5, m = 8`, the schedule begins with exactly 8 forwards:

```text
4F1 5F1 4F2 5F2 4F3 5F3 4F4 5F4
```

Then it starts backward:

```text
5B1 5B_1 4B1 4B_1
```

It should not start with 10 forwards.

2. In steady state, rank 4 should not run long bursts like 6 forwards followed by 6 backwards. It should look like short packets:

```text
4F5 5F5 5B2 5B_2 4B2 4B_2
4F6 5F6 5B3 5B_3 4B3 4B_3
...
```

3. On rank 0, after:

```text
9F5 9B5 9B_5
```

the next action should be:

```text
0F7
```

not:

```text
0B1
```

4. The desired schedule intentionally leaves bubbles in places where a greedy ready-queue scheduler would often run a ready backward too early. These bubbles are part of the paper schedule shape and help maintain the intended activation-memory profile.

## Upstream/reference algorithm candidates

The Sea AI Lab playground and public code contain a pattern-based construction for 1F1B-V.

Relevant upstream files:

```text
https://huggingface.co/spaces/sail/pipeline-parallelism-with-controllable-memory/raw/main/schedule1f1bv.py
https://github.com/sail-sg/zero-bubble-pipeline-parallelism/blob/main/megatron/core/pipeline_parallel/zerobubble/scheduler/v1f1b.py
```

Those implementations use symbols like:

```text
F f B b W w
```

and then drop/merge `W/w` in some modes. OLMo's implementation cannot directly use a split `B/W` schedule because backward is currently unsplit and represented as a two-slot `B, B_` block.

The expert problem is to adapt the upstream phase/pattern construction to this unsplit backward representation without losing the desired table shape.

## Desired output from the expert

We need an algorithm that, for arbitrary `p` and `m`, returns:

```python
dict[int, list[Optional[PipelineAction]]]
```

where each physical rank maps to a list of time slots. Each time slot is either:

```python
None
PipelineAction(stage_index, FORWARD, microbatch_index)
PipelineAction(stage_index, FULL_BACKWARD, microbatch_index)
PipelineAction(stage_index, FULL_BACKWARD_CONT, microbatch_index)
```

The algorithm must satisfy:

- exactly two virtual stages per physical rank
- V-shaped placement
- every `F(stage, mb)` appears exactly once
- every `B(stage, mb)` appears exactly once
- every `B_(stage, mb)` appears exactly once
- `B_` immediately follows its `B`
- forward dependencies are respected
- backward dependencies are respected only after successor `B_` completes
- the PP=5/m=8 output exactly matches the extracted reference table
- the stable phase should use short forward/backward packets similar to the reference, not long greedy bursts
- activation residency should remain close to the paper schedule profile

For PP=5/m=8, peak resident activations by rank in the extracted reference are:

```text
rank 0: 7
rank 1: 8
rank 2: 8
rank 3: 8
rank 4: 8
```

## Suggested development strategy

1. Treat `tmp/ref_1f1bv_pp5_schedule.json` as an oracle.
2. Build a pure schedule-generator function independent of torch/distributed runtime.
3. First reproduce PP=5/m=8 exactly.
4. Generalize to PP=4 and PP=8 with invariants:
   - dependency correctness
   - no duplicate/missing actions
   - bounded activation residency
   - no long steady-state bursts on the middle rank
5. Only then wire it back into `CustomSchedule1F1BV`.

## Current limitation summary

The runtime plumbing is mostly in place. The missing piece is the **general table generator**.

The current hardcoded PP=5/m=8 table is a useful known-good executable fixture, but it is not a production solution.
