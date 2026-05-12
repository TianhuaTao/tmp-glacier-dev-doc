# 1F1B-V schedule optimizer design

Date: 2026-05-03

Status: superseded design note. This document is useful for understanding the
exact-oracle/pattern-generator idea, but it is not the current production path.
The runtime now uses the generic symbolic 1F1B-V generator described in
`implementation_notes.md`, with later work focused on overlap and tick-exchange
tuning.

## Scope

This document frames 1F1B-V schedule generation as a constrained optimization problem and explains how to build it for the practical OLMo-core range:

```text
2 <= p <= 16
m <= 256
```

where:

```text
p = physical pipeline parallel degree
m = number of pipeline microbatches
S = number of virtual pipeline stages = 2p
```

The intended outcome is **not** a single naive exact solver in the training hot path. The scalable design should have two layers:

1. **Exact optimizer / oracle for small instances**
   - Used offline, in tests, and to derive/check patterns.
   - Can use OR-Tools CP-SAT, MILP, or another external solver.
   - Should reproduce the PP=5, m=8 reference table exactly when given the right objective/tie-breakers.

2. **Production generator for large instances**
   - Pure Python, deterministic, no external solver dependency.
   - Handles `p <= 16, m <= 256` cheaply at config time.
   - Built from the phase/pattern rules validated by the exact oracle.
   - Always runs the OLMo schedule validator before use.

This split matters because `p = 16, m = 256` creates thousands of schedulable units. A full exact time-indexed model can become too large for fast startup, especially if solved on every training launch.

## Schedule representation

OLMo-core currently represents a pipeline schedule as:

```python
dict[int, list[Optional[PipelineAction]]]
```

Each key is a physical PP rank. Each list entry is a time slot. A slot is one of:

```python
None
PipelineAction(stage_index, FORWARD, microbatch_index)
PipelineAction(stage_index, FULL_BACKWARD, microbatch_index)
PipelineAction(stage_index, FULL_BACKWARD_CONT, microbatch_index)
```

Important: OLMo uses **unsplit backward**. A backward occupies two consecutive slots:

```text
B, B_
```

The `B_` continuation is not a separate mathematical backward pass. It is a scheduling device that reserves the second unit of time. The previous stage may consume the gradient only after `B_` completes.

## V placement

For `S = 2p`, stage ownership is:

```python
rank(stage) = min(stage, 2 * p - 1 - stage)
```

For example, when `p = 5`:

```text
rank 0: stage 0 and stage 9
rank 1: stage 1 and stage 8
rank 2: stage 2 and stage 7
rank 3: stage 3 and stage 6
rank 4: stage 4 and stage 5
```

## Actions

For each virtual stage `s` and microbatch `i`, define:

```text
F[s, i] = forward action, duration 1
B[s, i] = backward action, duration 2
```

If the exact optimizer uses interval variables, `B[s, i]` can be modeled as a single interval of duration 2.

If it uses OLMo's table form directly, `B[s, i]` becomes:

```text
B[s, i] at t
B_[s, i] at t + 1
```

## Hard constraints

### Ownership

Each action must execute on the owner rank:

```text
rank(F[s, i]) = rank(s)
rank(B[s, i]) = rank(s)
```

### Rank resource

Each physical rank can execute at most one unit of work per time slot.

If using interval variables:

```text
NoOverlap(actions_on_rank[r])
```

If using a time-indexed binary model:

```text
sum(active_action_on_rank[r, t]) <= 1
```

### Forward dependencies

For all `s > 0`:

```text
start(F[s, i]) >= end(F[s - 1, i])
```

If communication should consume an additional schedule slot, use:

```text
start(F[s, i]) >= end(F[s - 1, i]) + comm_delay(s - 1, s)
```

Current schedule-table validation treats adjacent-stage data as available in the next schedule slot.

### Backward dependencies

For all `s < S - 1`:

```text
start(B[s, i]) >= end(B[s + 1, i])
```

Because `B` is duration 2, `end(B[s + 1, i])` corresponds to completion of the `B_` continuation.

Also:

```text
start(B[s, i]) >= end(F[s, i])
```

### Completion

Every action appears exactly once:

```text
all F[s, i] scheduled once
all B[s, i] scheduled once
```

The table expansion must include exactly one `B_` continuation immediately after each `B`.

## Memory model

A stage/microbatch activation becomes live after its forward finishes:

```text
live_after(F[s, i])
```

It is freed after its backward continuation finishes:

```text
free_after(B_[s, i])
```

For each rank `r` and time slot `t`:

```text
live_rank[r, t] =
    count((s, i) where rank(s) = r and end(F[s, i]) <= t < end(B[s, i]))
```

Memory cap:

```text
live_rank[r, t] <= memory_cap[r]
```

The PP=5, m=8 reference has peak resident activations:

```text
rank 0: 7
rank 1: 8
rank 2: 8
rank 3: 8
rank 4: 8
```

A useful default cap candidate is:

```text
memory_cap = 2 * (p - 1)
```

For `p = 5`, that is 8, matching the reference maximum. Rank 0 can naturally be below the cap.

## Objective choices

The exact optimizer needs a clearly specified objective. Different objectives can produce different valid schedules.

Recommended lexicographic objective:

1. Minimize makespan.
2. Minimize peak rank memory, or enforce a given cap first.
3. Minimize total idle slots.
4. Minimize long same-direction bursts in the stable phase.
5. Prefer the paper/playground order when tied.

For reproducing the paper table exactly, the objective may need shape tie-breakers. A generic minimum-makespan schedule under a memory cap may be valid but not textually identical to the paper's 1F1B-V plot.

## Why naive exact solving will not scale cleanly

At `p = 16, m = 256`:

```text
virtual stages = 32
forward actions = 32 * 256 = 8192
backward actions = 32 * 256 = 8192
total logical intervals = 16384
```

The OLMo table has:

```text
8192 F slots
8192 B slots
8192 B_ slots
24576 non-idle unit slots
```

Per rank, useful work is about:

```text
2 stages * 256 microbatches * (1 forward slot + 2 backward slots)
= 1536 non-idle slots
```

A time-indexed binary model with one variable per action per possible start time can become very large:

```text
O(actions * horizon)
```

For large `m`, this is too expensive to solve on every training startup.

## Proper build plan

### Phase 1: exact oracle

Build an optional exact optimizer outside the training hot path.

Initial scaffold:

```text
src/scripts/dev/pipeline_schedule_solver.py
```

The scaffold keeps solver imports guarded so OLMo-core does not require OR-Tools
at runtime. It currently encodes the core CP-SAT model: rank `NoOverlap`,
forward/backward dependencies, two-slot backward duration, and cumulative
activation-memory capacity.

The exact solver should:

- accept `p`, `m`, memory cap, objective settings
- emit OLMo `PipelineAction` tables
- emit text/JSON tables for comparison
- validate with the same schedule validator used by `CustomSchedule1F1BV`
- reproduce `tmp/ref_1f1bv_pp5_schedule.json` for `p = 5, m = 8`

Useful solver options:

```text
OR-Tools CP-SAT interval variables
MILP with start-time integer variables and disjunctive constraints
time-indexed CP-SAT for very small cases only
```

CP-SAT interval variables are the most natural fit.

### Phase 2: pattern extraction

Use the exact oracle and upstream pattern code to derive a deterministic schedule construction.

Inputs:

```text
p
m
backward_width = 2
memory_cap = 2 * (p - 1)
```

Output:

```text
rank -> slotted action table
```

The generator should be phase-based, not greedy:

```text
warmup
stable packet repeat
cooldown
```

The stable phase should use bounded packets similar to the PP=5 reference:

```text
middle rank packet:
  lowF(k), highF(k), highB(k - offset), highB_(...), lowB(...), lowB_(...)
```

The exact packet formula depends on rank and distance from the middle, which is what still needs to be derived.

### Phase 3: production integration

Once the deterministic pattern generator is correct:

1. Replace the current greedy baseline in `CustomSchedule1F1BV`.
2. Remove the hardcoded PP=5/m=8 path, or keep it only as a test fixture.
3. Keep the schedule validator always enabled for this custom schedule.
4. Keep plot comparison tools for debugging.

## Proposed exact CP-SAT model

This is the clean mathematical formulation for the oracle.

Variables:

```text
start_F[s, i] integer
start_B[s, i] integer
interval_F[s, i] duration 1
interval_B[s, i] duration 2
makespan integer
```

Constraints:

```text
interval_F[s, i].start = start_F[s, i]
interval_B[s, i].start = start_B[s, i]

NoOverlap(intervals owned by each rank)

start_F[s, i] >= start_F[s - 1, i] + 1
start_B[s, i] >= start_B[s + 1, i] + 2
start_B[s, i] >= start_F[s, i] + 1

makespan >= start_B[0, i] + 2 for all i
```

Memory can be encoded with Boolean ordering variables:

```text
live[s, i, t] = end_F[s, i] <= t and t < end_B[s, i]
sum(live[s, i, t] for stages on rank r) <= memory_cap[r]
```

For interval CP, memory can also be modeled with cumulative/resource constraints if each activation lifetime is represented as an interval from `end_F` to `end_B`.

Objective:

```text
minimize makespan
then minimize idle/burst penalties
```

For exact paper reproduction, add tie-break penalties:

```text
penalize executing a backward when a paper-pattern forward packet should be preferred
penalize more than 2 consecutive F or 2 consecutive B in stable phase
penalize rank-local action order differing from extracted reference when p=5,m=8
```

The last tie-break is only for oracle validation, not for general scheduling.

## Proposed production generator interface

The eventual production function should be pure and cheap:

```python
def generate_1f1b_v_order(
    pp_size: int,
    n_microbatches: int,
    *,
    memory_cap: int | None = None,
) -> dict[int, list[PipelineAction | None]]:
    ...
```

It should raise a clear error when:

```text
pp_size < 2
n_microbatches < 1
num_stages != 2 * pp_size
```

It should not import torch or distributed libraries.

## Test plan

Exact reference tests:

```text
p=5, m=8 matches tmp/ref_1f1bv_pp5_schedule.json exactly
```

Correctness tests:

```text
p in {2, 3, 4, 5, 8, 16}
m in {1, 2, p, 2p, 4p, 256}
```

For each:

- all actions present once
- no ownership violations
- no dependency violations
- every `B` followed by `B_`
- peak memory within configured cap when feasible
- makespan is finite and reasonably close to expected analytical bubble

Shape tests:

- no long stable-phase bursts on the middle rank
- rank 0 does not launch all stage-0 forwards before doing high-stage work
- middle rank alternates short forward/backward packets after warmup

Performance tests:

- generating `p=16, m=256` should take well under one second in pure Python
- validator should also be cheap enough at config time

## Recommendation

Build the exact solver as an **oracle**, not as the production path.

Use it to discover and verify the closed-form/pattern generator. The production generator should be deterministic and solver-free, because training jobs should not depend on solving a large constraint problem during startup.

The current OLMo runtime plumbing is close enough. The missing piece is the general phase/pattern construction for unsplit two-slot backward.
