# 1F1B-V implementation notes

**Audience:** an expert or coding agent implementing 1F1B-V in a codebase that already supports interleaved 1F1B.

**Date:** 2026-05-02

## Executive summary

We want a pipeline-parallel schedule that reduces the activation-memory imbalance of 1F1B without requiring a split backward pass. V-Half and V-Min are attractive memory-efficient schedules, but their main versions use split backward units (`B` for input-gradient computation and `W` for weight-gradient computation). That can be awkward with `torch.compile` and AOTAutograd-style compiled training, where backward regions are often captured as graph segments rather than exposed as independently schedulable `B` and `W` units.

**1F1B-V** is the practical compromise discussed here:

- It uses **two virtual pipeline chunks per physical rank**.
- It keeps **normal unsplit backward**; no `B/W` split is required.
- It changes the virtual-stage placement from standard round-robin interleaving to a **V-shaped / mirrored placement**.
- Its purpose is to reduce activation-memory imbalance by pairing an early, long-lifetime chunk with a late, short-lifetime chunk on the same physical rank.
- It is **not throughput-dominating** standard interleaved 1F1B. At the same `p`, `m`, `F`, and unsplit `B`, it can have a larger warmup/cooldown bubble. The penalty becomes much less important when the number of microbatches is large.

The main implementation task is not to rewrite autograd. It is to make the interleaved-1F1B machinery support this stage-to-rank mapping:

```text
standard interleaved, v = 2:
  stage: S0 S1 S2 S3 S4 S5 S6 S7
  rank:  R0 R1 R2 R3 R0 R1 R2 R3

1F1B-V:
  stage: S0 S1 S2 S3 S4 S5 S6 S7
  rank:  R0 R1 R2 R3 R3 R2 R1 R0
```

For `p` physical pipeline ranks and `2p` virtual stages:

```python
def rank_for_stage(stage_id: int, pp_size: int) -> int:
    assert 0 <= stage_id < 2 * pp_size
    return min(stage_id, 2 * pp_size - 1 - stage_id)


def stages_for_rank(rank: int, pp_size: int) -> list[int]:
    assert 0 <= rank < pp_size
    return [rank, 2 * pp_size - 1 - rank]
```

## Sources and useful links

- **Pipeline Parallelism with Controllable Memory**: introduces V-shape schedules and mentions 1F1B-V as applying V-shape to 1F1B without `B/W` split, reducing peak activation memory asymptotically to about `2/3` of 1F1B.  
  <https://arxiv.org/abs/2405.15362>

- **Sea AI Lab blog post for the same work**: high-level explanation and links.  
  <https://sail.sea.com/blog/articles/57>

- **Megatron-LM interleaved pipeline paper**: describes interleaved pipeline parallelism with virtual pipeline stages.  
  <https://arxiv.org/abs/2104.04473>

- **PyTorch pipeline parallelism docs**: `ScheduleInterleaved1F1B` is a multi-stage-per-rank schedule; PyTorch also exposes custom schedule infrastructure via `PipelineScheduleMulti`.  
  <https://docs.pytorch.org/docs/2.11/distributed.pipelining.html>

- **PyTorch `torch.compile` FAQ**: useful background on why distributed training plus compiled backward regions is hard; AOTAutograd wraps forward/backward pairs and eager `.backward()` treats compiled backward graph regions as ops.  
  <https://docs.pytorch.org/docs/2.11/user_guide/torch_compiler/torch.compiler_faq.html>

## Motivation

In vanilla 1F1B, early pipeline stages tend to hold activations longer than later stages. The first stage is usually the activation-memory bottleneck, while later stages have unused activation-memory headroom.

The key memory idea behind V-shaped placement is simple:

```text
long-lifetime activation chunk + short-lifetime activation chunk
    -> place them on the same physical rank
```

Standard interleaved 1F1B with two virtual chunks per rank uses repeated / round-robin placement. For `p = 4`:

```text
stage: S0 S1 S2 S3 S4 S5 S6 S7
rank:  R0 R1 R2 R3 R0 R1 R2 R3
```

This reduces pipeline bubbles relative to non-interleaved 1F1B, but it does not intentionally pair long-lifetime chunks with short-lifetime chunks. Rank 0 receives `S0` and `S4`; rank 3 receives `S3` and `S7`. The memory pressure can still be uneven.

1F1B-V uses mirrored placement:

```text
stage: S0 S1 S2 S3 S4 S5 S6 S7
rank:  R0 R1 R2 R3 R3 R2 R1 R0
```

Each physical rank owns one chunk from the first half and one chunk from the second half:

```text
R0: S0 and S7
R1: S1 and S6
R2: S2 and S5
R3: S3 and S4
```

This is the reason to implement it: **same normal backward semantics as 1F1B/interleaved 1F1B, but better activation-memory balancing.**

## What 1F1B-V is not

1F1B-V is not the same as standard interleaved 1F1B. It uses two virtual chunks per physical rank, but the placement is different.

It is also not V-Half or V-Min. V-Half/V-Min are stronger memory schedules, but the main versions schedule `F`, `B`, and `W` separately. 1F1B-V keeps the backward pass monolithic:

```text
V-Half / V-Min:
  F, B, W are separate schedulable units
  requires backward split
  stronger memory reduction, but harder with torch.compile/autograd

1F1B-V:
  F and normal backward only
  no B/W split
  weaker memory reduction, but much easier to integrate
```

## Terminology and assumptions

Use the following notation throughout the implementation:

```text
p  = number of physical pipeline ranks
m  = number of pipeline microbatches
v  = number of virtual stages per rank; for 1F1B-V, v = 2
S  = total number of virtual stages = 2p
F  = forward time of one virtual chunk
B  = normal unsplit backward time of one virtual chunk
```

Do not confuse:

```text
larger global batch size
```

with:

```text
larger number of pipeline microbatches m
```

Pipeline bubble is amortized by `m`, not by the per-microbatch tensor size. Increasing `micro_batch_size` may improve kernel efficiency, but it does not directly reduce the pipeline bubble. Increasing `num_microbatches` does.

## Stage placement

### Standard interleaved 1F1B, two chunks per rank

```python
def interleaved_rank_for_stage(stage_id: int, pp_size: int) -> int:
    return stage_id % pp_size


def interleaved_stages_for_rank(rank: int, pp_size: int) -> list[int]:
    return [rank, rank + pp_size]
```

For `p = 4`:

```text
stage_id: 0  1  2  3  4  5  6  7
rank:     0  1  2  3  0  1  2  3
```

### 1F1B-V placement

```python
def v_rank_for_stage(stage_id: int, pp_size: int) -> int:
    assert 0 <= stage_id < 2 * pp_size
    return min(stage_id, 2 * pp_size - 1 - stage_id)


def v_stages_for_rank(rank: int, pp_size: int) -> list[int]:
    assert 0 <= rank < pp_size
    return [rank, 2 * pp_size - 1 - rank]
```

For `p = 4`:

```text
stage_id: 0  1  2  3  4  5  6  7
rank:     0  1  2  3  3  2  1  0
```

The global forward path is still:

```text
S0 -> S1 -> S2 -> ... -> S(2p-1)
```

The backward path is still the reverse:

```text
S(2p-1) -> ... -> S2 -> S1 -> S0
```

Do not reverse the model layers themselves. The model's logical layer order remains unchanged. Only the placement of virtual chunks onto physical ranks changes.

## Communication pattern

For each virtual boundary `s -> s + 1`:

```python
def fwd_next_stage(stage_id: int, pp_size: int) -> int | None:
    if stage_id + 1 >= 2 * pp_size:
        return None
    return stage_id + 1


def fwd_peer(stage_id: int, pp_size: int) -> int | None:
    nxt = fwd_next_stage(stage_id, pp_size)
    if nxt is None:
        return None
    src = v_rank_for_stage(stage_id, pp_size)
    dst = v_rank_for_stage(nxt, pp_size)
    return None if src == dst else dst
```

For `p = 4`, forward rank transitions are:

```text
S0 -> S1: R0 -> R1
S1 -> S2: R1 -> R2
S2 -> S3: R2 -> R3
S3 -> S4: R3 -> R3   local handoff; no inter-rank send
S4 -> S5: R3 -> R2
S5 -> S6: R2 -> R1
S6 -> S7: R1 -> R0
```

Compared with standard interleaved placement:

```text
standard interleaved:
  R0 -> R1 -> R2 -> R3 -> R0 -> R1 -> R2 -> R3

1F1B-V:
  R0 -> R1 -> R2 -> R3 -> R3 -> R2 -> R1 -> R0
```

So 1F1B-V has the same communication class as two-way interleaved 1F1B: roughly two virtual chunks per rank and roughly doubled pipeline-boundary traffic compared with non-interleaved 1F1B. It may even have one fewer inter-rank boundary because the middle boundary is local, but it sends traffic in both directions along the pipeline links.

Implementation consequence: do not assume forward communication always goes from `rank` to `rank + 1`, and do not assume backward communication always goes from `rank` to `rank - 1`. Compute communication peers from virtual stage IDs.

## Bubble-rate analysis from our discussion

The main way 1F1B-V can be worse than standard interleaved 1F1B is a larger warmup/cooldown bubble.

This is the simplified analytical model we used in discussion:

```text
p  = physical PP degree
m  = number of pipeline microbatches
F  = forward time of one virtual chunk
B  = normal unsplit backward time of one virtual chunk
```

Each rank owns two virtual chunks, so useful work per rank per microbatch is:

```text
2F + 2B = 2(F + B)
```

For standard interleaved 1F1B with two virtual chunks per rank, the usual large-`m` additive bubble model is:

```text
T_bubble_interleaved ≈ (p - 1)(F + B)
```

The corresponding idle fraction is:

```text
idle_interleaved ≈ (p - 1)(F + B)
                    / [2m(F + B) + (p - 1)(F + B)]

                 = (p - 1) / [2m + (p - 1)]
```

For 1F1B-V, the simplified model from our discussion is:

```text
T_bubble_1F1B-V ≈ (p - 1)(2F + B)
```

The corresponding idle fraction is:

```text
idle_1F1B-V ≈ (p - 1)(2F + B)
              / [2m(F + B) + (p - 1)(2F + B)]
```

Therefore the additive-bubble ratio is:

```text
T_bubble_1F1B-V / T_bubble_interleaved
  ≈ (2F + B) / (F + B)
  = 1 + F / (F + B)
```

For a transformer-like rough assumption `B ≈ 2F`:

```text
T_bubble_1F1B-V / T_bubble_interleaved ≈ 4/3
```

and:

```text
idle_1F1B-V ≈ 2(p - 1) / [3m + 2(p - 1)]
```

Example with `B = 2F`:

| `p` | `m` | interleaved idle | 1F1B-V idle | extra idle |
|---:|---:|---:|---:|---:|
| 8 | 32 | 9.9% | 12.7% | +2.9 percentage points |
| 8 | 64 | 5.2% | 6.8% | +1.6 percentage points |
| 8 | 128 | 2.7% | 3.5% | +0.8 percentage points |
| 8 | 256 | 1.3% | 1.8% | +0.4 percentage points |
| 16 | 128 | 5.5% | 7.3% | +1.8 percentage points |
| 16 | 256 | 2.8% | 3.8% | +0.9 percentage points |

Important caveat: this formula is a useful implementation-planning model, not a substitute for a schedule-table validator. The actual bubble depends on the exact local priority rule, communication blocking behavior, chunk runtimes, and whether the implementation uses a static schedule or greedy ready-queue scheduling. The implementation should include a schedule visualizer and an analytical idle-time counter.

## Large microbatch count makes 1F1B-V less concerning

The extra bubble is an `O(p / m)` cost. If `m >> p`, the absolute gap versus standard interleaved 1F1B gets small.

A practical heuristic:

```text
m < 4p:
  Be careful. Bubble can dominate.

m ≈ 4p to 8p:
  1F1B-V may be acceptable if memory savings are important.

m ≥ 8p:
  The extra bubble is usually modest.

m ≥ 16p:
  The extra bubble is often nearly negligible compared with real-world noise
  from kernels, comms, and stage imbalance.
```

This only applies if `m` means **number of pipeline microbatches**. If global batch grows by increasing `micro_batch_size` instead of `num_microbatches`, the pipeline bubble is not amortized.

## When 1F1B-V can still be worse

Assume implementation maturity, endpoint imbalance, and layer-count adjustment are handled. The remaining ways 1F1B-V can still lose are:

1. **Larger bubble than standard interleaved 1F1B.**  
   This is the fundamental throughput tradeoff. With small or moderate `m`, standard interleaved 1F1B should usually be faster at the same chunk runtimes.

2. **Communication ordering and blocking.**  
   The communication volume is roughly the same class as two-way interleaved 1F1B, but the traffic pattern differs. V placement uses the pipeline links in both directions. If the runtime has blocking recv/send behavior or poor overlap, the schedule may expose extra waits.

3. **Pairwise stage-time imbalance.**  
   Each rank owns a pair:

   ```text
   rank r owns S_r and S_(2p-1-r)
   ```

   The pairwise sum should be balanced:

   ```text
   time(S0) + time(S(2p-1))
     ≈ time(S1) + time(S(2p-2))
     ≈ ...
   ```

   Reducing one layer on the first and/or last physical worker can help when embeddings or LM head create endpoint overhead.

4. **Microbatches become too small.**  
   Large `m` is good for bubble, but if it forces a tiny microbatch size, GEMM/attention efficiency can drop. Bubble reduction does not compensate if kernels become inefficient.

5. **Memory benefit depends on actual activation sizes.**  
   V placement assumes the activation burden is mostly tied to stage lifetime and roughly comparable chunk activation sizes. FlashAttention, sequence parallelism, checkpointing, nonuniform layer types, MoE layers, or heterogeneous activation sizes can change the balance.

6. **More complex local scheduling.**  
   If the current interleaved implementation hard-codes round-robin stage placement, it may be safer to implement a new `Schedule1F1BV` than to mutate the existing schedule in place.

## Implementation strategy

### Preferred high-level design

Implement a new schedule variant, for example:

```text
Schedule1F1BV
```

or a configuration flag on the interleaved scheduler:

```text
virtual_stage_placement = "round_robin" | "v_shape"
```

The cleanest abstraction is:

```python
stage_to_rank: Callable[[int], int]
rank_to_stages: Callable[[int], list[int]]
```

If the existing interleaved schedule is already built around logical virtual stage IDs and a stage-to-rank mapper, 1F1B-V may be mostly a placement change. If the current implementation assumes `stage_id % pp_size`, then more refactoring is needed.

### Partitioning

Partition the model into `2p` virtual chunks:

```text
chunk 0, chunk 1, ..., chunk 2p - 1
```

The logical model order remains:

```text
chunk 0 -> chunk 1 -> ... -> chunk 2p - 1
```

Assign chunks to ranks using V placement:

```text
rank 0: chunk 0 and chunk 2p - 1
rank 1: chunk 1 and chunk 2p - 2
...
rank p - 1: chunk p - 1 and chunk p
```

Layer allocation should target balanced pairwise compute. For a transformer with expensive embeddings or LM head, adjust endpoints, for example by moving one transformer layer away from the first or last rank if needed.

### Forward and backward behavior

For each microbatch:

```text
forward:
  S0 -> S1 -> ... -> S(2p-1)

backward:
  S(2p-1) -> ... -> S1 -> S0
```

Backward is the normal stage backward. Do not split into `dX` and `dW` schedules.

### Communication rules

Use virtual stage boundaries, not physical rank arithmetic:

```python
for s in range(2 * p - 1):
    src_rank = rank_for_stage(s, p)
    dst_rank = rank_for_stage(s + 1, p)

    if src_rank == dst_rank:
        # Local tensor handoff. Do not enqueue P2P comm.
        pass
    else:
        # Forward sends activation from src_rank to dst_rank.
        # Backward sends input gradient from dst_rank to src_rank.
        pass
```

Potential pitfall: existing pipeline code may assume a monotonic peer pattern. 1F1B-V violates that assumption in the second half of the model.

### Schedule generation options

#### Option A: reuse the existing interleaved scheduler with a new mapper

This is viable if the scheduler:

- accepts arbitrary `stage_id -> rank` mapping,
- supports multiple local stages per rank,
- computes send/recv peers from adjacent virtual stages,
- does not assume round-robin placement in local priority decisions.

Implementation steps:

1. Set `num_virtual_stages = 2 * pp_size`.
2. Set `stages_for_rank(rank) = [rank, 2 * pp_size - 1 - rank]`.
3. Ensure stage IDs remain global logical stage IDs.
4. Ensure forward boundary `s -> s + 1` uses `rank_for_stage(s)` and `rank_for_stage(s + 1)`.
5. Ensure the middle boundary `p - 1 -> p` is local on rank `p - 1`.
6. Run schedule-table validation before running a real model.

#### Option B: implement a new dependency-based schedule generator

This is safer if the current implementation hard-codes interleaved assumptions.

Define tasks:

```text
F(s, mb) = forward of virtual stage s for microbatch mb
B(s, mb) = unsplit backward of virtual stage s for microbatch mb
```

Basic dependencies:

```text
F(s, mb) depends on F(s - 1, mb), for s > 0
B(s, mb) depends on B(s + 1, mb), for s < 2p - 1
B(s, mb) depends on F(s, mb)
```

Useful deterministic ordering constraints:

```text
F(s, mb) should occur before F(s, mb + 1)
B(s, mb) should occur before B(s, mb + 1)
```

Resource constraint:

```text
Only one operation runs on a physical rank at a time.
rank = rank_for_stage(s, p)
```

Local priority recommendation:

```text
1. Prefer ready backward tasks when they release activations and do not starve the pipeline.
2. Prefer older microbatches for deterministic buffer behavior.
3. Use the existing interleaved depth-first policy as a starting point, but validate idle time.
```

The generator should emit a static schedule table, or a deterministic ready-queue policy that can be visualized as a schedule table for fixed `p` and `m`.

## Pseudocode: mapping and peer computation

```python
from __future__ import annotations


def rank_for_stage(stage_id: int, pp_size: int) -> int:
    """V-shaped placement for 1F1B-V with two virtual stages per rank."""
    if pp_size <= 0:
        raise ValueError("pp_size must be positive")
    if not (0 <= stage_id < 2 * pp_size):
        raise ValueError(f"stage_id must be in [0, {2 * pp_size})")
    return min(stage_id, 2 * pp_size - 1 - stage_id)


def stages_for_rank(rank: int, pp_size: int) -> list[int]:
    """Global virtual stage IDs owned by a physical pipeline rank."""
    if pp_size <= 0:
        raise ValueError("pp_size must be positive")
    if not (0 <= rank < pp_size):
        raise ValueError(f"rank must be in [0, {pp_size})")
    return [rank, 2 * pp_size - 1 - rank]


def forward_peer(stage_id: int, pp_size: int) -> int | None:
    """Destination rank for forward activation from this stage, or None for local/no next."""
    if stage_id + 1 >= 2 * pp_size:
        return None
    src = rank_for_stage(stage_id, pp_size)
    dst = rank_for_stage(stage_id + 1, pp_size)
    return None if src == dst else dst


def backward_peer(stage_id: int, pp_size: int) -> int | None:
    """Destination rank for backward gradient from this stage to previous stage."""
    if stage_id - 1 < 0:
        return None
    src = rank_for_stage(stage_id, pp_size)
    dst = rank_for_stage(stage_id - 1, pp_size)
    return None if src == dst else dst
```

## Validation checklist

### 1. Static mapping validation

For each `p` in tests, verify:

```text
len(stages_for_rank(r, p)) == 2 for every rank r
all stages 0..2p-1 are assigned exactly once
rank_for_stage(s, p) == rank_for_stage(2p - 1 - s, p)
```

For `p = 4`, expected:

```text
rank 0 -> [0, 7]
rank 1 -> [1, 6]
rank 2 -> [2, 5]
rank 3 -> [3, 4]
```

### 2. Schedule-table validation

For fixed `p` and `m`, generate the schedule table and verify:

- Every `F(s, mb)` occurs exactly once.
- Every `B(s, mb)` occurs exactly once.
- No physical rank has two operations in the same timeslot.
- All forward dependencies are respected.
- All backward dependencies are respected.
- Every inter-rank forward send has a matching receive.
- Every inter-rank backward send has a matching receive.
- The middle boundary `S(p-1) -> S(p)` uses local handoff.
- The schedule drains completely before optimizer step.

### 3. Correctness tests

Run deterministic tests against a non-pipeline or known-good pipeline baseline:

```text
p = 2, 4, 8 if available
m = 1, 2, p, 2p, 8p
microbatch shapes: fixed and, if supported, variable sequence length
precision modes: fp32 first, then bf16/fp16
```

Check:

- loss equivalence,
- parameter gradient equivalence within tolerance,
- no missing gradients,
- no stale activation buffers,
- deterministic dropout/RNG behavior if applicable,
- correct behavior with activation checkpointing if enabled,
- correct behavior with tied/shared parameters if the model has them.

Because 1F1B-V does not split backward, it should avoid many of the special correctness hazards of split `B/W` scheduling.

### 4. Memory tests

Record activation-memory peak per rank and compare against standard interleaved 1F1B.

Expected qualitative result:

```text
standard interleaved:
  higher max-rank activation skew

1F1B-V:
  more balanced per-rank activation peak
```

The controllable-memory paper reports 1F1B-V as asymptotically about `2/3` of 1F1B activation memory. Relative to your standard interleaved implementation, the exact number depends on your partitioning, activation sizes, checkpointing, sequence parallelism, and attention implementation.

### 5. Performance tests

Measure:

- end-to-end step time,
- per-rank idle time,
- per-rank forward/backward time,
- send/recv wait time,
- peak memory,
- throughput versus `m`.

Compare at least:

```text
standard interleaved 1F1B, v = 2
1F1B-V, v = 2
```

Run at:

```text
m = 4p, 8p, 16p
```

If 1F1B-V is much slower than the bubble model predicts, inspect communication ordering and blocking waits first.

## Notes on `torch.compile`

1F1B-V is more plausible with `torch.compile` than V-Half/V-Min because it keeps backward as a normal monolithic backward. However, schedule control flow and P2P communication should generally stay outside the compiled model graph. Compile the stage modules, not the whole pipeline scheduler.

Practical guidance:

- Keep stage forward signatures stable.
- Keep microbatch tensor shapes stable where possible.
- Avoid data-dependent Python control flow inside compiled stage modules.
- Do not expect `torch.compile` to expose `B` and `W` as separately schedulable units.
- Test with `backend="eager"` / `backend="aot_eager"` before full inductor compilation if failures occur.

## Acceptance criteria

A reasonable first implementation can be considered successful if:

1. It supports `p >= 2`, `v = 2`, and arbitrary `m` allowed by the existing interleaved scheduler constraints.
2. It preserves exact logical model order: `S0 -> S1 -> ... -> S(2p-1)`.
3. It assigns stages using V placement:

   ```text
   rank r -> [r, 2p - 1 - r]
   ```

4. It passes gradient-equivalence tests against a known-good baseline.
5. It has a schedule visualizer or static validator showing no dependency violations or rank conflicts.
6. It reduces peak activation-memory skew versus standard interleaved 1F1B on a representative model.
7. At large `m`, throughput degradation versus standard interleaved 1F1B is consistent with measured or predicted idle-time differences.

## Bottom-line recommendation

Implement 1F1B-V as a **V-shaped virtual-stage placement mode for two-way interleaved 1F1B**.

Use it when:

```text
activation-memory imbalance is blocking the run,
B/W split is undesirable,
num_microbatches is large enough to amortize extra bubble,
and communication/order validation passes.
```

Do not use it blindly when memory is already fine and the only goal is throughput. In that case, standard interleaved 1F1B is likely faster.

## Implementation log

### 2026-05-02 initial OLMo-core implementation pass

Added a separate schedule type rather than changing the existing interleaved schedule in place:

```python
PipelineScheduleType.custom_1F1B_V
```

The existing schedule remains:

```python
PipelineScheduleType.custom_interleaved_1F1B
```

Key code changes:

- `custom_1F1B_V` defaults to `PipelineSplitStyle.v`, so `TransformerPipelineParallelConfig.split_model()` builds rank-local stage pairs as `[rank, 2 * pp_size - 1 - rank]`.
- `CustomScheduleInterleaved1F1B` now has a `placement_style = "loop"` class attribute and still uses the old loop mapping by default.
- Config validation rejects `custom_interleaved_1F1B` with explicit V style and rejects `custom_1F1B_V` with explicit loop style. Stage splitting and schedule generation must agree.
- `CustomSchedule1F1BV` subclasses the custom interleaved schedule and uses `placement_style = "v"`.
- `CustomSchedule1F1BV` uses the generic symbolic six-token 1F1B-V pattern generator. It validates that every `F(s, mb)` and unsplit `B(s, mb)` appears once, stage ownership matches V placement, and forward/backward dependencies are satisfied.
- The earlier dependency-greedy generator produced legal but non-1F1B-V-shaped tables, so it has been removed from the production schedule implementation.
- Adjacent-stage dependencies become ready on the next schedule slot. Inter-rank P2P is enqueued in the producer slot, while same-rank middle-boundary handoff is direct. An earlier draft used a two-slot inter-rank delay, which introduced unnecessary idle blanks between `0F0`, `0F1`, `0F2`, etc.
- `debug_save_pp_schedule()` and `draw_pipeline_timeline()` accept `microbatch_index_offset`. Runtime auto-plots use the default `0` so plot labels match NVTX annotations such as `0F0` and `7B3`. Use `microbatch_index_offset=1` only when comparing against paper figures that label the first microbatch as batch 1 instead of batch 0.
- Full backward dependencies wait for the `FULL_BACKWARD_CONT` continuation slot. An earlier draft marked input gradients available at the `B` slot, which could visually and logically overlap adjacent backwards such as `1B1` and `0B1`.
- Same-rank adjacent virtual stages now use explicit local handoff instead of P2P. This is required for the middle V boundary `S(p - 1) -> S(p)`.
- The generic symbolic generator reproduces the PP=5, m=8 paper-reference shape without a runtime hardcoded fixture, including the middle-rank warmup of 8 forward stage actions followed by the first backward pair.
- Activation offload schedule annotation is disabled for `CustomSchedule1F1BV` for now because the current `configure_offload()` rank-skew heuristic is loop-interleaved specific.

Important current limitation:

The generated table is now schedule-correct and practical for the PP=4 MoE run, but the transport backend is still NCCL P2P. P2P overlap and NCCL resource contention remain the main speed-tuning surface.

How to switch the MoE script for comparison:

```python
pp_config=TransformerPipelineParallelConfig(
    degree=PP_DIM,
    schedule=PipelineScheduleType.custom_1F1B_V,
    use_custom_stage_implementation=True,
    split_points=SPLIT_POINTS,
)
```

Keep the existing interleaved baseline as:

```python
schedule=PipelineScheduleType.custom_interleaved_1F1B
```

Tests added:

- `src/test/train/train_module/transformer/config_test.py`
  - default loop placement for `custom_interleaved_1F1B`
  - default V placement for `custom_1F1B_V`
  - rejection of mismatched explicit split styles
- `src/test/train/train_module/transformer/pipeline_schedule_test.py`
  - V mapping for `p = 4`
  - schedule completeness and stage ownership for small `p, m`
  - rejection of non-`2 * pp_size` virtual stage counts
  - local middle-boundary detection
- same-rank middle-boundary P2P skip behavior without cache mutation
- activation residency bounds for representative `p, m` schedule tables

Example plot command for the PP=5 paper-style reference labels:

```python
from types import SimpleNamespace
from olmo_core.distributed.parallel.pipeline_parallel import debug_save_pp_schedule
from olmo_core.train.train_module.transformer.pipeline.pipeline_schedule import CustomSchedule1F1BV

schedule = CustomSchedule1F1BV.__new__(CustomSchedule1F1BV)
schedule.pp_group_size = 5
schedule._num_stages = 10
schedule._n_microbatches = 8
schedule._stages = [SimpleNamespace(stage_index_to_group_rank={}) for _ in range(2)]
schedule.configure_pipeline_order()
debug_save_pp_schedule(
    schedule,
    filename="tmp/pp_schedule_1f1bv_p5_m8_mb1.png",
    microbatch_index_offset=1,
)
```

Reference extraction artifacts for the PP=5 paper plot:

```text
tmp/ref_1f1bv_pp5_schedule.txt
tmp/ref_1f1bv_pp5_schedule.json
tmp/generated_1f1bv_pp5_schedule.txt
tmp/generated_1f1bv_pp5_schedule.json
tmp/compare_ref_vs_generated_1f1bv_pp5.txt
```

The extracted reference uses 0-based stage IDs and 1-based microbatch IDs. A backward is represented as two slots, `stageBmb` followed by `stageB_mb`, to match the current unsplit-backward schedule representation.

Current implementation status:

- Runtime 1F1B-V schedule generation always uses the generic symbolic generator.
- The old PP=5, m=8 paper-reference fixture has been removed from runtime code.
- The extracted PP=5, m=8 reference rows are kept only as a text backup:

```text
docs/1f1b_v_pp5_m8_reference_fixture_backup.txt
```

The generic 1F1B-V generator follows the paper/playground six-symbol construction:

```text
F f B W b w
```

and maps symbols to OLMo actions as:

```text
F -> low-stage FORWARD
f -> high-stage FORWARD
B -> high-stage FULL_BACKWARD
W -> high-stage FULL_BACKWARD_CONT
b -> low-stage FULL_BACKWARD
w -> low-stage FULL_BACKWARD_CONT
```

The previous dependency-greedy generator has been removed from the production
schedule implementation because it can produce legal tables that do not have the
desired 1F1B-V shape.
- PP=5 middle-rank warmup shape against the paper reference: 8 forward stage actions followed by the first backward pair

## Runtime correctness and overlap status

`CustomSchedule1F1BV` intentionally reuses the `_step_microbatches()` executor
from `CustomScheduleInterleaved1F1B`. The subclass changes placement and the
action table, while the executor owns the common machinery:

- running `FORWARD`, `FULL_BACKWARD`, and `FULL_BACKWARD_CONT` actions
- launching forward and backward P2P sends/recvs
- managing local same-rank handoffs at the middle of the V
- tracking per-microbatch forward and backward caches
- waiting for P2P inputs before compute

This shared-executor design is still the right direction, but the executor must
be dependency-aware. A schedule table is not enough by itself; async P2P buffers
must be ready before the exact action that consumes them.

### Why overlap is harder for V than looped interleaving

Looped interleaved 1F1B with `p = 4, v = 2` owns stages like:

```text
rank 0: S0, S4
rank 1: S1, S5
rank 2: S2, S6
rank 3: S3, S7
```

1F1B-V owns mirrored stages:

```text
rank 0: S0, S7
rank 1: S1, S6
rank 2: S2, S5
rank 3: S3, S4
```

The V placement puts one physical rank at the turn-around boundary (`S3 -> S4`
for `p = 4`). That rank has local forward and backward handoffs, while other
ranks are exchanging traffic for the low-stage and high-stage halves of the V.
The result is a tighter pattern of:

```text
forward recv / forward send / backward grad recv / backward grad send
```

than standard looped interleaving. The old overlap rule was timing-based: launch
P2P and wait a fixed later scheduler tick. That was usually enough for looped
interleaving because it has more natural slack and a more regular rank-to-rank
traffic pattern. It was not enough for V, where an adjacent-stage recv can be
consumed at the start of the next slot.

The executor now tracks outstanding P2P by logical key:

```text
("F", src_stage, dst_stage, microbatch)
("B", src_stage, dst_stage, microbatch)
```

Before running a forward action, it waits for the matching forward activation
recv if the action is not first stage and not a same-rank local handoff. Before
running a backward action, it waits for the matching backward gradient recv if
the action is not last stage and not a same-rank local handoff. The executor also
keeps the `P2POp` objects alive until their handles complete, which helps avoid
buffer-lifetime surprises when async sends refer to tensors popped from caches.

### Current stable overlap mode

Full undifferentiated forward-plus-backward P2P overlap was unsafe for V: it
reintroduced NaN loss at step 1. The current stable mode is op-level overlap:

```python
class CustomSchedule1F1BV(CustomScheduleInterleaved1F1B):
    enable_p2p_overlap = True
    p2p_overlap_ops = frozenset(("F_SEND", "F_RECV", "B_RECV"))
```

This means:

```text
forward activation sends: overlapped
forward activation recvs: overlapped
backward gradient recvs:  overlapped, waited only before the consuming backward
backward gradient sends:  blocking / waited immediately
```

This is correct in the current tests and PP=4 MoE training runs, with no NaN
loss observed after the op-level policy change.

### Current PP=4 MoE measurement

The current 1F1B-V implementation delivered the intended memory tradeoff:

```text
1F1B-V:              761 TFLOPs/GPU
custom interleaved:  823 TFLOPs/GPU

1F1B-V PP rank memory:              108-109 GB on all 4 PP ranks
custom interleaved PP rank memory:  164 / 142 / 120 / 102 GB
```

Throughput is now within about 7.5% of the custom interleaved baseline:

```text
761 / 823 = 92.5%
```

The measured gap is now close to the schedule bubble estimate:

```text
1F1B-V bubble:             13.5% active ~= 86.5%
custom interleaved bubble:  8.6% active ~= 91.4%
bubble-only throughput ratio: 86.5 / 91.4 = 94.6%
observed throughput ratio:    761 / 823 = 92.5%
```

So the previous slowdown was mostly runtime communication/wait behavior, not the
V schedule table itself. The current result is promising: V gives a large memory
balancing improvement while keeping throughput close to interleaved 1F1B.

Historical context: before the op-level overlap policy, a conservative
forward-only overlap mode measured around `540-548 TFLOPs/GPU`, while
interleaved measured `740-823 TFLOPs/GPU` depending on the run. That earlier gap
was too large to explain by bubble rate alone.

Profiler follow-up: a PP=4 trace showed rank 1 delaying `6F2` until rank 0
finished `7B_1`, even though `6F2` only needs the activation from rank 2's
earlier `5F2`. The relevant schedule window is:

```text
rank 0: 7B_0 7F1 7B1 7B_1
rank 1: ..   6B0 6B_0 6F2
rank 2: 5F2  ..   ..    5B0
```

The cause was the coarse V safety rule `p2p_overlap_kinds = {"F"}`: it blocked
all outstanding backward P2P, including a speculative backward recv
`7B1 -> 6B1` that `6F2` does not consume. The overlap policy is now more precise:

```python
CustomSchedule1F1BV.p2p_overlap_ops = frozenset(("F_SEND", "F_RECV", "B_RECV"))
```

So V still blocks backward sends (`B_SEND`) for safety, but allows backward recvs
to remain outstanding until the exact backward action consumes them. This removed
the false dependency from `6F2` to `7B_1` while keeping the current correctness
guardrail around asynchronous backward sends.

### Runtime tick-point exchange bubbles

A newer profiler issue is not a symbolic schedule bubble and not necessarily a
wrong P2P wait. It appears when two adjacent PP ranks perform work at the same
schedule tick where each rank's next operation depends on the other rank's
current operation finishing.

Example pattern from 1F1B-V:

```text
rank 0: 0F7 7F6
rank 1: 6B6 1F7
```

In the symbolic table, `7F6` and `1F7` can be placed in the same tick as the
neighboring work that produces their input. In the real runtime, however, the
next operation cannot start until the peer's producer finishes and the P2P
transfer is ready. If the paired operations have any runtime skew, the faster
rank waits at the tick boundary. This can show up as many small bubbles in the
profiler even though the schedule table has no explicit blank cells.

More generally:

```text
if op(r, t + 1) consumes data produced by op(peer, t),
and op(peer, t) is aligned with op(r, t) in the same schedule tick,
then runtime skew in op(peer, t) can create a bubble before op(r, t + 1).
```

This is especially visible in V placement because mirrored ranks often exchange
forward activations and backward gradients in opposite directions. Symbolically
the exchange is compact, but operationally it creates a tight rendezvous.

Potential mitigation: generate an alternative schedule variant that pulls one
additional forward ahead, either globally on all ranks or selectively on ranks
that participate in these exchange patterns. The goal is to replace:

```text
tick t:     producer on peer
tick t+1:   consumer on this rank
```

with a layout where the consumer's input was produced one tick earlier. That
adds slack between producer completion and consumer start, reducing sensitivity
to per-stage runtime skew and NCCL rendezvous timing.

Feasibility notes:

- This is feasible in principle because the schedule generator already has the
  full global table and can detect same-tick or next-tick cross-rank producer /
  consumer edges.
- The cost is activation memory: pulling one more forward ahead increases the
  number of live forward activations on at least the affected ranks. In the
  simplest global version, expect roughly one extra activation copy per rank.
- The schedule remains dependency-correct if the pulled-forward action is ready
  and if its backward is not pulled earlier in a way that violates 1F1B-V's
  intended memory profile.
- A selective version is more attractive than a global version but harder: it
  needs a local rule that avoids introducing new exchange bubbles elsewhere.
- This should be treated as a schedule-family knob, not a replacement for the
  current 1F1B-V table:

```text
custom_1F1B_V                 # current low-memory V schedule
custom_1F1B_V_prefetch_F1     # one-extra-forward/slack variant
```

Suggested implementation path:

1. Add an offline table analysis that marks every edge where a consumer starts
   immediately after a producer on another rank at the same tick boundary.
2. Count these edges per rank and per stage pair and report them beside bubble
   rate in the generated schedule text.
3. Prototype a conservative global variant that pulls one forward ahead after
   warmup, then compare:
   - peak live activations by rank
   - explicit schedule bubble rate
   - number of tick-point exchange edges
   - profiler bubbles and TFLOPs
4. Only after the global variant shows promise, try a selective/rank-local
   variant.

This is a real research/implementation problem: the optimal static schedule
should account not only for dependency legality and activation memory, but also
for expected runtime skew between stages. The current symbolic bubble counter
does not see this class of bubble.

Status update:

- `format_pp_schedule_text()` now reports:
  - `peak_live_activations_by_rank`
  - `tick_exchange_edges`
  - `bidirectional_tick_exchanges`
  - a small sample list of tight cross-rank producer -> consumer edges
- `debug_save_pp_schedule()` includes the tight exchange-edge count in the plot
  title.
- `CustomSchedule1F1BV.forward_pull_ahead_extra_activations` is an experimental
  table-generation knob. The default remains `0`. Setting it to `1` allows the
  warmup/pull-ahead pass to move forward actions earlier when doing so costs at
  most one extra live activation.

PP=4, `m=16` candidate artifacts:

```text
tmp/1f1bv_pull_ahead/pp4_m16_pull_fwd_plus0.png
tmp/1f1bv_pull_ahead/pp4_m16_pull_fwd_plus0.txt
tmp/1f1bv_pull_ahead/pp4_m16_pull_fwd_plus1.png
tmp/1f1bv_pull_ahead/pp4_m16_pull_fwd_plus1.txt
tmp/1f1bv_pull_ahead/pp4_m16_pull_fwd_plus2.png
tmp/1f1bv_pull_ahead/pp4_m16_pull_fwd_plus2.txt
tmp/1f1bv_pull_ahead/pp4_m16_pull_fwd_plus3.png
tmp/1f1bv_pull_ahead/pp4_m16_pull_fwd_plus3.txt
```

Observed symbolic metrics:

| extra forward activation budget | bubble rate | peak live activations/rank | tight exchange edges | bidirectional exchanges |
| --- | ---: | ---: | ---: | ---: |
| `+0` | `13.51%` | `6` | `151` | `46` |
| `+1` | `13.51%` | `7` | `96` | `2` |
| `+2` | `11.93%` | `8` | `107` | `13` |
| `+3` | `11.93%` | `9` | `96` | `3` |

The `+1` variant is the clean first runtime experiment: it keeps explicit
symbolic bubble unchanged, spends exactly one more live activation per rank, and
removes almost all bidirectional tick-point exchanges. The `+2/+3` variants may
still be worth profiling, but they are less clean: they reduce explicit idle
slots while reintroducing more tight exchange edges than `+1` in this PP=4,m=16
case.

Selective per-rank pull-ahead is now supported as an offline/runtime table knob
too. Instead of one global integer, `forward_pull_ahead_extra_activations` can be
a mapping or sequence of per-rank budgets. For PP=4,m=16, sweeping all rank
subsets with `+1` on selected ranks produced:

```text
tmp/1f1bv_pull_ahead_selective/summary.txt
tmp/1f1bv_pull_ahead_selective/pp4_m16_selective_*.png
tmp/1f1bv_pull_ahead_selective/pp4_m16_selective_*.txt
```

Best observed symbolic candidates:

| selected ranks with `+1` | bubble rate | peak live activations by rank | peak sum | tight edges | bidirectional |
| --- | ---: | --- | ---: | ---: | ---: |
| `r0,r2,r3` | `13.51%` | `{0:7, 1:6, 2:7, 3:7}` | `27` | `95` | `2` |
| `r0,r1,r2,r3` | `13.51%` | `{0:7, 1:7, 2:7, 3:7}` | `28` | `96` | `2` |
| `r0,r1` | `13.51%` | `{0:7, 1:7, 2:6, 3:6}` | `26` | `118` | `23` |
| baseline | `13.51%` | `{0:6, 1:6, 2:6, 3:6}` | `24` | `151` | `46` |

So selective can beat global `+1` on this metric: `r0,r2,r3` has one fewer
tight edge than global `+1`, the same bidirectional count, and one fewer total
live activation. The effect is not monotonic: `r1,r2` actually made tight edges
slightly worse than baseline, so the subset needs to be chosen from schedule
analysis rather than guessed.

PP=8, `m=32` selective sweep:

```text
tmp/1f1bv_pull_ahead_selective_pp8_m32/summary.txt
tmp/1f1bv_pull_ahead_selective_pp8_m32/pp8_m32_selective_*.png
tmp/1f1bv_pull_ahead_selective_pp8_m32/pp8_m32_selective_*.txt
```

All `2^8` rank subsets were evaluated with a `+1` budget on selected ranks. The
summary file contains every candidate, sorted by bidirectional exchanges, tight
edges, activation peak sum, and bubble rate. A focused set of plots was saved
for the baseline, global `+1`, and the best candidates.

Key PP=8,m=32 results:

| selected ranks with `+1` | bubble rate | peak sum | peak max | tight edges | bidirectional |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | `14.67%` | `96` | `12` | `649` | `171` |
| best <=3 ranks: `r0,r1,r4` | `14.67%` | `99` | `13` | `583` | `125` |
| best 2 ranks: `r0,r4` | `14.67%` | `98` | `13` | `583` | `126` |
| global `+1` | `14.67%` | `104` | `13` | `585` | `106` |

For PP=8,m=32, global `+1` has the lowest bidirectional exchange count among
the swept `+1` subsets, but selective low-budget variants are still interesting:
`r0,r1,r4` removes most of the tight-edge count improvement while spending only
three extra activation slots instead of eight. The best small subsets heavily
involve ranks `0` and `4`, which suggests the most valuable slack is around the
outer/folded V boundaries rather than evenly distributed across all ranks.

### Next speed target

The next optimization is optional rather than urgent: make backward-gradient
sends overlap safely too. The likely direction is per-peer/per-direction
ordering:

- preserve deterministic ordering for `dist.batch_isend_irecv()`
- wait before consuming exact recv buffers
- allow unrelated P2P to remain outstanding
- serialize only conflicting backward-gradient streams between the same rank pair

Recommended ablations:

```text
V no overlap
V forward-only overlap
V F_SEND/F_RECV/B_RECV overlap     # current stable mode
V full ordered backward overlap
custom interleaved 1F1B baseline
```

Add timing counters around P2P waits split by kind (`F` vs `B`) before spending
more time on schedule-table changes. If the wait-time counters show most of the
gap in backward-gradient waits, the optimization target is confirmed.

### Dedicated PP-P2P process group

Pipeline stage P2P can still slow down overlapped compute because NCCL
`SendRecv` kernels remain resident while waiting for the peer. This is a general
problem for both custom interleaved 1F1B and 1F1B-V when physical stage runtimes
are skewed.

Global NCCL environment variables such as `NCCL_MAX_NCHANNELS` or
`NCCL_NTHREADS` are too broad for this experiment because EP and DDP collectives
also use NCCL. The implementation now supports an optional dedicated NCCL process
group for pipeline activation/gradient P2P only:

```python
TransformerPipelineParallelConfig(
    ...,
    p2p_use_separate_group=True,
    p2p_nccl_max_ctas=2,
    p2p_nccl_min_ctas=1,
    p2p_nccl_high_priority=False,
)
```

Implementation details:

- The normal PP mesh/group remains unchanged.
- The dedicated P2P group is created with
  `dist.new_subgroups_by_enumeration()` from the full mesh, so all ranks enter
  subgroup creation in the same global order.
- `CustomPipelineStage.group` remains the normal PP group.
- `CustomPipelineStage.p2p_group` is used only by activation/gradient
  `dist.P2POp` sends and recvs.
- `CustomPipelineStage` verifies that the P2P group has the same rank order and
  size as the normal PP group, so `group_peer=stage_rank` remains valid.
- Schedule initialization warms up both the normal PP group and the P2P group
  with an all-rank `all_reduce`, because the first collective on a P2P group
  cannot be a partially participating P2P operation.
- Auto-generated schedule text reports `uses_separate_p2p_group`.

Recommended low-resource PP-P2P benchmark matrix:

```text
default PP group
separate PP-P2P group, max_ctas=4, min_ctas=1
separate PP-P2P group, max_ctas=2, min_ctas=1
separate PP-P2P group, max_ctas=1, min_ctas=1
```

The expected tradeoff is that lower `max_ctas` may make P2P transfers longer but
reduce interference with overlapped transformer kernels. The optimum may differ
for intra-node NVLink and inter-node links.

Targeted test command:

```bash
pytest -q src/test/train/train_module/transformer/config_test.py \
  src/test/train/train_module/transformer/pipeline_schedule_test.py
```

Schedule plot command used during debugging:

```python
from types import SimpleNamespace
from olmo_core.distributed.parallel.pipeline_parallel import debug_save_pp_schedule
from olmo_core.train.train_module.transformer.pipeline.pipeline_schedule import CustomSchedule1F1BV

s = CustomSchedule1F1BV.__new__(CustomSchedule1F1BV)
s.pp_group_size = 4
s._num_stages = 8
s._n_microbatches = 16
s._stages = [SimpleNamespace(stage_index_to_group_rank={}) for _ in range(2)]
s.configure_pipeline_order()
debug_save_pp_schedule(s, filename="tmp/pp_schedule_1f1bv_p4_m16.png")
```

A PP=5 reference image from the paper is stored locally at:

```text
tmp/ref_1f1bv-pp5.png
```

The closest generated comparison is:

```text
tmp/pp_schedule_1f1bv_p5_m8.png
```
