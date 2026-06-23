# MoE Global Load Balancing Loss

Date: 2026-06-23

Status: active design.

## Purpose

This note records the design for adding global load balancing loss (global LBL)
to the new OLMo DDP MoE stack. It covers:

- the math we want
- what the current OLMo code already supports
- what Megatron-LM's `global_aux_loss` actually does
- the target OLMo implementation plan
- expected runtime overhead
- interface and testing changes

This note is only about the new DDP MoE path:

```text
OLMoDDPTrainModule
  -> OLMoDDPModel / MoEFusedV2Transformer
  -> OLMoDDPTransformerBlock
  -> MoERouterV2
```

Legacy MoE support is out of scope.

## Short Answer

Megatron's global LBL is not the expensive exact "wait until all gradient
accumulation microbatches are known, then backprop one final global loss"
variant. Megatron uses an online running average of globally reduced expert
counts:

```text
forward microbatch 1 uses average counts over microbatch 1
forward microbatch 2 uses average counts over microbatches 1..2
...
forward microbatch M uses average counts over microbatches 1..M
```

Each microbatch still backprops normally when the schedule reaches its backward.
No delayed backward, retained full-step graphs, or aux-loss prepass is needed.

The target OLMo implementation should follow this Megatron-style online design
first. It gives most of the intended "global batch" behavior with small runtime
overhead and fits the existing DDP MoE train loop.

The paper "Demons in the Detail" defines a true global-batch LBL when the full
balance batch's expert frequency is available before computing the loss. Its
gradient-accumulation buffer algorithm is explicitly an approximation to that
true objective. Megatron implements this buffered/online variant.

## LBL Scope Comparison

`balance batch` means the token scope used to compute the hard expert-selection
frequency `f_i`. It is not necessarily the same as the optimizer global batch.

| LBL scope | Count/frequency source | Probability/source-score term | Communication | Is it true global over the optimizer batch? | Notes |
| --- | --- | --- | --- | --- | --- |
| Local microbatch | Current rank's current microbatch | Current rank's current microbatch | None | No | Existing OLMo `local_batch`. Tightest constraint; can force each small/domain-homogeneous microbatch to use all experts. |
| Synchronized current microbatch | Current microbatch all-reduced over the balance group, e.g. DP/CP | Local current microbatch contribution, summed by DDP | One `[num_experts]` all-reduce per router forward | No | True over the current distributed microbatch only. Useful, but does not expand the balance batch across GA. |
| GA-buffered online global | Current microbatch counts all-reduced, accumulated in a per-router buffer during gradient accumulation | Current microbatch local contribution uses the running count average/buffer | One `[num_experts]` all-reduce per router forward plus local buffer state | No, unless there is only one GA microbatch | This is the paper's approximate algorithm and Megatron's `global_aux_loss`. It expands the effective balance batch online without changing backward scheduling. |
| Exact optimizer-batch global | Final counts from all ranks and all GA microbatches in the optimizer step | Final probability sum from all ranks and all GA microbatches | Requires a prepass, delayed backward, or retained graphs | Yes | Mathematically clean but expensive in OLMo's current train loop. Not recommended as first landing. |

Sequence-level or `instance` LBL is a separate local balance scope: it computes
balance per sequence/instance rather than across the microbatch. It is useful
for a different behavior but is not the global-batch method discussed here.

## Useful Terms

Balance batch:

```text
the set of tokens used to compute f_i, the hard expert-selection frequency
```

Changing the balance batch changes the training objective even if the model,
optimizer, and language-modeling batch are otherwise similar.

GA-buffered:

```text
gradient-accumulation-buffered
```

During one optimizer step, the router keeps a temporary buffer of synchronized
expert counts:

```text
buffer = 0

microbatch 1:
  buffer += all_reduce(counts_mb1)
  compute LBL using buffer

microbatch 2:
  buffer += all_reduce(counts_mb2)
  compute LBL using buffer

...

after optimizer step:
  reset buffer = 0
```

This is online. Early microbatches do not see counts from later microbatches.

## Notation

For one routed MoE layer:

```text
E = number of routed experts
K = top-k experts per token
G = balancing process group
m = local gradient-accumulation microbatch index within one optimizer batch
T_m = number of valid tokens in microbatch m across group G
```

For rank `r` in group `G`:

```text
p_{r,m,t,i} = router probability or normalized affinity for local token t and expert i
z_{r,m,t,k} = selected expert index for local token t and top-k slot k
```

Local expert assignment counts:

```text
c_{r,m,i} = sum_t sum_k 1[z_{r,m,t,k} == i]
```

Globally reduced current-microbatch counts:

```text
C_{m,i} = sum_{r in G} c_{r,m,i}
```

For fixed-length, no-padding training:

```text
T_m = local_num_tokens_m * |G|
```

With padding or token masks:

```text
T_m = (sum_i C_{m,i}) / K
```

because `C` counts top-k assignments, not unique tokens.

## Base Switch-Style LBL

For a balancing group with global expert counts `C_i` and total valid tokens
`T`, the Switch/GShard-style loss is:

```text
a_i = C_i / (K * T)
P_i = (1 / T) * sum_{tokens in group} p_{token,i}

L = alpha * E * sum_i a_i * P_i
```

Equivalently:

```text
L = alpha * E / (K * T^2) * sum_i C_i * Psum_i
```

where:

```text
Psum_i = sum_{tokens in group} p_{token,i}
```

Implementation detail:

- `C_i` comes from hard top-k routing and should be detached.
- Gradients flow through `Psum_i`, i.e. through router probabilities or
  normalized affinities.

## Distributed Local-Contribution Form

Each rank only has local router probabilities. Let:

```text
Psum_{r,i} = sum_{local tokens on rank r} p_{r,t,i}
```

The global objective can be decomposed across ranks:

```text
L = sum_{r in G} alpha * E / (K * T^2) * sum_i C_i * Psum_{r,i}
```

So each rank can compute a local contribution using:

```text
local_loss_r = alpha * E / (K * T^2) * sum_i C_i.detach() * Psum_{r,i}
```

The DDP gradient reduction convention determines whether an extra group-size
factor is required. This must be validated against OLMo's `MultiGroupDDP`
gradient averaging behavior instead of copied blindly from another stack.

## Exact Global Optimizer-Batch LBL

The mathematically exact global optimizer-batch version would use final counts
from every microbatch in the accumulation window:

```text
C_i^step = sum_{m=1..M} C_{m,i}
T^step = sum_{m=1..M} T_m
Psum_i^step = sum_{m=1..M} sum_{r in G} Psum_{r,m,i}

L_step = alpha * E / (K * (T^step)^2) * sum_i C_i^step * Psum_i^step
```

This is expensive in the current OLMo train loop because
`OLMoDDPTrainModule.train_batch()` backprops each microbatch as it is processed.
Computing `C_i^step` before early microbatch backward would require one of:

- delay backward until all microbatch forwards finish, retaining all graphs
- run a no-grad routing prepass to collect counts, then run normal training
- use previous-step or EMA counts

The first two options add substantial memory or compute overhead. They are not
the recommended first implementation.

## Paper Framing

The paper "Demons in the Detail: On Implementing Load Balancing Loss for
Training Specialized Mixture-of-Expert Models" argues that microbatch LBL is
too strict when microbatches are small or domain-homogeneous. In that case, the
router is pushed to distribute even domain-specific tokens uniformly across all
experts, which works against specialization.

The paper's clean global-batch objective is:

```text
LBL_global = E * sum_i fbar_i * pbar_i
```

where `fbar_i` is the expert selection frequency over the balance batch and
`pbar_i` is the average router probability over that same balance batch.

The implementation trick is to rewrite the probability term as an average over
parallel groups or local contributions:

```text
LBL_global = mean_j E * sum_i fbar_i * p_i^j
```

Only `fbar_i` needs synchronization, so the communication payload is the
expert-count/frequency vector with shape `[num_experts]`.

When the desired balance batch spans gradient-accumulation microbatches, the
paper uses a buffer of synchronized expert counts and resets it after the
optimizer step. That algorithm approximates the clean global-batch objective
because early microbatches cannot use counts from later microbatches.

## Megatron-LM Reference

Reference checkout:

```text
/workspace/ref/Megatron-LM
```

Main files:

```text
megatron/core/transformer/moe/router.py
megatron/core/transformer/moe/moe_utils.py
megatron/core/distributed/finalize_model_grads.py
tests/unit_tests/transformer/moe/test_aux_loss.py
```

Megatron exposes:

```text
--moe-router-load-balancing-type global_aux_loss
```

It also supports combinations such as:

```text
--moe-router-load-balancing-type aux_loss seq_aux_loss global_aux_loss
--moe-aux-loss-coeff 0.5 1.0 2.0
```

### Megatron Process Groups

Megatron uses different groups for normal and global aux loss:

```text
aux_loss:
  reduce counts over tp_cp_group

global_aux_loss:
  reduce counts over tp_dp_cp_group
```

`tp_dp_cp_group` is built as "tensor parallel x data parallel x context
parallel", excluding pipeline parallel. It is the group of ranks that jointly
hold distinct token shards for the same router layer within one PP stage.

### Megatron Formula

Megatron's helper:

```python
switch_load_balancing_loss_func(
    probs,
    tokens_per_expert,
    total_num_tokens,
    topk,
    num_experts,
    moe_aux_loss_coeff,
)
```

computes:

```text
Psum_i = probs.sum(dim=0)

loss = sum_i Psum_i * tokens_per_expert_i
       * num_experts * coeff
       / (topk * total_num_tokens * total_num_tokens)
```

This matches:

```text
alpha * E / (K * T^2) * sum_i C_i * Psum_i
```

### Megatron Online Global Accumulator

Megatron's `TopKRouter._apply_global_aux_loss()` does:

```python
global_tokens_per_expert, local_num_tokens, total_num_tokens = (
    get_tokens_per_expert_and_token_count(
        routing_map=routing_map,
        reduce_group=self.tp_dp_cp_group,
        topk=self.topk,
    )
)

self.global_tokens_per_expert += global_tokens_per_expert
self.ga_steps += 1
averaged_tokens_per_expert = self.global_tokens_per_expert / self.ga_steps

global_aux_loss = switch_load_balancing_loss_func(
    probs=scores_for_aux_loss,
    tokens_per_expert=averaged_tokens_per_expert,
    total_num_tokens=total_num_tokens,
    topk=self.topk,
    num_experts=self.config.num_moe_experts,
    moe_aux_loss_coeff=global_aux_loss_coeff,
)
```

Megatron's source currently spells this local variable as
`averated_tokens_per_expert`; the spelling above is normalized.

So Megatron's "global" counts are:

```text
Cbar_{m,i} = (1 / m) * sum_{j=1..m} C_{j,i}
```

and the microbatch `m` loss uses:

```text
local_loss_{r,m}
  = alpha * E / (K * T_m^2) * sum_i Cbar_{m,i} * Psum_{r,m,i}
```

This is an online approximation to full-step global LBL. It is accumulation
aware, but early microbatches are not recomputed when later counts become
available.

Therefore Megatron should be described as:

```text
TP/DP/CP-synchronized current-microbatch counts
  + GA-buffered online accumulation
```

not as only DP-synchronized current-microbatch balance. The synchronization
makes each current count global across the active balance group. The buffer
expands the balance scope across gradient-accumulation microbatches.

### Megatron Reset Lifecycle

Megatron resets router temporary tensors after the accumulated training step:

```python
if config.moe_router_load_balancing_type == "global_aux_loss" ...:
    module.reset_global_aux_loss_tracker()
```

This happens from `finalize_model_grads.reset_model_temporary_tensors()`.

### Megatron Scaling Notes

Megatron attaches the aux loss to router probabilities with
`MoEAuxLossAutoScaler`, not by adding it directly to the scalar LM loss.

For logging, `global_aux_loss` passes:

```python
needs_dp_avg=False
```

because the metric's reduce group already includes DP.

For `calculate_per_token_loss`, Megatron has extra scaling comments around
`num_local_tokens * tp_cp_group.size()`. OLMo should not copy this directly
unless we add an equivalent per-token-loss mode and verify the same gradient
normalization path.

## Current OLMo State

Relevant files:

```text
OLMo-core/src/olmo_core/nn/moe/loss.py
OLMo-core/src/olmo_core/nn/moe/v2/router.py
OLMo-core/src/olmo_core/nn/ddp/block.py
OLMo-core/src/olmo_core/nn/ddp/model.py
OLMo-core/src/olmo_core/train/train_module/transformer/ddp_train_module.py
```

Current OLMo loss granularities:

```python
MoELoadBalancingLossGranularity.local_batch
MoELoadBalancingLossGranularity.instance
```

Interpretation:

```text
local_batch:
  rank-local microbatch loss

instance:
  per-sequence loss, averaged over local sequences; CP counts can be reduced
  across the CP group
```

`MoERouterV2.forward()` returns aux-loss inputs:

```python
aux_loss_info = (
    scores,
    logits,
    batch_size_per_expert,
    batched_batch_size_per_expert,
    loss_div_factor,
)
```

`OLMoDDPTransformerBlock._attach_routed_aux_loss()` later calls:

```python
self.routed_experts_router.compute_aux_loss(*aux_loss_info)
```

and attaches the returned aux loss to the activation with
`attach_auxiliary_loss()`.

Training backprops each microbatch immediately in the non-PP path. The PP path
also schedules forward/backward without waiting for all microbatch forwards to
complete before any backward. Therefore exact final-window global LBL is not a
natural fit for the current train loop.

## OLMo Target Design

Add a Megatron-style online global LBL for new DDP MoE.

Proposed enum:

```python
class MoELoadBalancingLossGranularity(StrEnum):
    local_batch = "local_batch"
    instance = "instance"
    global_batch = "global_batch"
```

or, if we want to avoid ambiguity:

```python
global_aux_loss = "global_aux_loss"
```

The behavior should be documented as online/global-running, not exact
final-window global.

## Latest Implementation Plan

Land the feature in phases.

Phase 1: synchronous Megatron-style online global LBL.

```text
router forward:
  use existing batch_size_per_expert [E]
  return it in aux_loss_info

compute_aux_loss / attach:
  all-reduce counts over dense_dp_cp_group
  update per-router GA count buffer
  compute aux loss from current local scores and buffered global counts
  attach aux loss through the existing block path
```

This is the lowest-risk first landing. It keeps the train loop and block
interfaces close to the current code, and matches Megatron's algorithmic shape.

Phase 1.5: async count all-reduce, if profiling shows the tiny collectives are
visible.

OLMo's router already returns `aux_loss_info`, and
`OLMoDDPTransformerBlock._attach_routed_aux_loss()` computes and attaches the
aux loss after routed/shared expert work has been formed. That gives us a
natural overlap opportunity:

```text
router forward:
  start async all-reduce of [E] counts
  stash the work handle / reduced-count tensor in aux_loss_info

expert/shared work:
  runs while the [E] all-reduce is in flight

attach aux loss:
  wait on the handle
  update the GA buffer
  compute and attach the global LBL
```

This requires a slightly wider `aux_loss_info` interface and careful recompute
handling, but does not require changing the microbatch backward schedule.

Phase 2: deferred per-microbatch batched count reduction, only after profiling.

In non-PP schedules, we could collect per-layer local counts and local
probability sums during forward, then perform one stacked all-reduce like
`[num_local_moe_layers, num_experts]` near the end of the microbatch before
backward. This can reduce small collective launch count, but it is a larger
interface change: the model/train module needs a "flush deferred router aux
losses before backward" step. PP, activation checkpointing, and layer ownership
make this harder, so it should not be the first implementation.

Do not implement exact end-of-global-batch LBL first. If the final counts are
only known after the full GA/global batch, then early microbatches have already
backpropped in the current OLMo schedule. Using those final counts exactly
requires delayed backward, a no-grad routing prepass, or graph retention.

### Router State

`MoERouterV2` should own temporary state:

```python
global_tokens_per_expert: Tensor[E]
global_lb_steps: scalar
global_lb_group: Optional[ProcessGroup]
```

These should be runtime-only tensors, not checkpointed model state. In the
current OLMo router style, they can use the same hidden-tensor pattern as:

```text
_batch_size_per_expert
_load_balancing_loss
_score_bias_batch_size_per_expert
```

or be non-persistent buffers if we are confident the DDP wrapper will ignore
them correctly. The hidden-tensor pattern is more consistent with existing
router metrics and mutable counters.

### Process Group Mapping

Megatron:

```text
tp_dp_cp_group
```

OLMo today has no TP support in DDP MoE, so the matching group is:

```text
dense_dp_cp_group
```

This group:

- includes DP ranks
- includes CP ranks
- excludes PP ranks
- is local to the current PP stage

With no CP:

```text
dense_dp_cp_group == dp_group
```

With CP:

```text
dense_dp_cp_group == dense_mesh flattened over (dp, cp)
```

This is the group of ranks whose local token shards should contribute to one
router layer's global balancing counts.

Important: do not use `dist.WORLD` when PP is enabled. That would mix routers
from different layers/stages.

### Parallelism Interactions

Global LBL is a router-statistics operation. It should follow the dense/router
token sharding topology, not the expert-parameter topology.

EP:

```text
expert parallelism controls where selected experts execute
global LBL counts which global expert ids the router selected
```

Use router counts with shape `[num_global_experts]`, currently
`batch_size_per_expert`, before any expert-local slicing. Do not reduce only
over `ep_mp_group` or `ep_dp_group`. Those groups are about expert dispatch or
expert parameter ownership, not the full dense/router token population.

Global LBL can still affect EP throughput. Because it relaxes local balance,
one EP rank can receive more local routed tokens even when global counts are
balanced. In dropless EP this can reduce throughput. If this shows up in
profiling, consider a very small local/microbatch LBL term in addition to the
global LBL.

PP:

```text
pipeline parallelism partitions layers
global LBL must not mix statistics from different PP stages
```

Each PP stage should reduce counts only among the DP/CP peers that own the same
stage's layer. `dense_dp_cp_group` is stage-local under PP. `dist.WORLD` is
wrong: it mixes different layers/stages and can also hang if stages execute
different MoE collectives in different orders.

Reset timing must also respect PP. The per-router GA buffer should reset after
the complete optimizer-batch pipeline work has finished, not after a single
forward chunk or pipeline bubble.

CP:

```text
context parallelism shards tokens from the same logical sequence/batch
global LBL should include all CP token shards
```

When CP is enabled, reduce over DP x CP, not DP alone. Reducing over DP only
would make each CP shard balance independently and would no longer match the
intended global balance batch.

For padding or masks, derive the LBL token denominator from the reduced
assignment counts:

```text
total_valid_tokens = global_counts.sum() / top_k
```

Megatron's simple average by `ga_steps` is exact only when each GA microbatch
has the same number of valid tokens. If CP, packing, padding, or masks create
variable valid-token counts, a token-weighted accumulator is safer.

Failure modes to guard against:

- wrong group: `WORLD`, EP-only, DP-only under CP, or a group crossing PP stages
- wrong count shape: local expert counts instead of global expert-id counts
- wrong denominator: CE `loss_div_factor` reused where reduced assignment counts
  are needed
- wrong gradient scale: effective aux-loss strength changes with DP/CP size
- recompute double-counting: activation checkpoint recompute advances the GA
  buffer or launches a second logical count update
- uneven collectives: some ranks skip the count all-reduce because their local
  token count is zero or a branch skips MoE
- wrong reset timing: buffer reset before all GA/PP backwards that depend on it
  have finished

### Where To Wire The Group

Add model/block/router plumbing similar to existing CP and post-batch hooks:

```text
OLMoDDPTrainModule builds dense_dp_cp_group
  -> model part receives dense_dp_cp_group
  -> each MoE block forwards it to routed_experts_router
```

Possible code surfaces:

```python
MoERouterV2.apply_global_load_balance_group(group)
OLMoDDPTransformerBlock.apply_global_load_balance_group(group)
OLMoDDPModel.apply_global_load_balance_group(group)
```

or a more general router process-group method:

```python
MoERouterV2.apply_router_aux_loss_group(group)
```

Avoid hiding this inside `apply_cp()`: global LBL also needs DP when CP is off,
and `apply_cp()` is not called for ordinary DP-only training.

### Forward-Time Algorithm

For the Phase 1 synchronous implementation, each routed router aux-loss path
should:

1. Compute normal routing scores and expert indices.
2. Reuse existing local counts, currently `batch_size_per_expert`.
3. All-reduce counts over `global_lb_group`.
4. Add the detached global counts into `global_tokens_per_expert`.
5. Increment `global_lb_steps`.
6. Compute:

   ```text
   averaged_tokens_per_expert =
       global_tokens_per_expert / global_lb_steps
   ```

7. Compute LBL using current local `scores` and the averaged global counts.
8. Attach aux loss as today.

For Phase 1.5 async overlap, split steps 3 and 4-7:

```text
router forward:
  launch async all-reduce for counts and carry the handle in aux_loss_info

compute_aux_loss / attach:
  wait on the handle
  update global_tokens_per_expert and global_lb_steps
  compute the LBL
```

Do not update the GA buffer until the reduced counts are ready and we know this
logical forward should contribute. This matters for activation checkpoint
recompute.

The current `loss_div_factor` is CE-oriented. For global LBL we should either:

- compute `total_num_tokens` explicitly from the all-reduced counts, or
- pass a router-specific LBL denominator through `aux_loss_info`

The explicit count-derived denominator is less surprising and handles padding
or token masks better:

```python
total_num_tokens = global_tokens_current.sum() / top_k
```

for the no-mask case this equals:

```python
scores.shape[0] * global_lb_group.size()
```

### Recompute And Checkpoint Safety

The global counter must not advance twice for the same logical forward.

Existing OLMo aux-loss attachment already passes `accumulate_metrics=False`
during checkpoint recompute in some rowwise paths. Global LBL should reuse the
same idea:

```text
original forward:
  update global count tracker

checkpoint recompute:
  do not update global count tracker
```

However, global LBL has a sharper requirement than metrics: the aux loss should
use the same averaged counts that were intended for the original forward. If a
router forward can be recomputed under activation checkpointing, the
implementation should either:

- freeze the averaged count snapshot into `aux_loss_info`, or
- make the recompute path recover the original snapshot, or
- fail closed for global LBL plus router recompute until this is handled

Do not let checkpoint recompute read a later accumulated global counter and
silently change the aux-loss gradient.

### Reset Lifecycle

Add a reset hook:

```python
MoERouterV2.reset_global_load_balance_tracker()
```

Call it after all local microbatch backward work for the optimizer batch is
complete.

Candidate OLMo locations:

```text
OLMoDDPTrainModule.train_batch()
  -> model.finalize_grad_reduce()
  -> model.post_batch()
  -> metrics
```

`model.post_batch()` is already where router expert-bias updates run. Resetting
the global LBL tracker there is natural as long as it happens after all
backward work that can read attached aux losses.

The detached `load_balancing_loss` metric is tracked separately, so the global
count tracker can be reset before metric recording if we do not plan to log the
tracker directly.

Dry run should also reset this state.

## Training Dynamics Sensitivity

Megatron-style global LBL reduces sensitivity to tiny local microbatch
composition, but it does not make router training invariant to microbatch size,
DP size, CP size, or GA layout.

For fixed-length, no-padding training, the online balance scope seen by
microbatch `m` is roughly:

```text
local_valid_tokens_per_microbatch * |dense_dp_cp_group| * m
```

and the largest balance scope in the optimizer step is:

```text
local_valid_tokens_per_microbatch * |dense_dp_cp_group| * num_ga_microbatches
```

The following changes can alter training dynamics:

- `local_valid_tokens_per_microbatch`: changes how tight the balance constraint
  is for early microbatches.
- `dense_dp_cp_group` size: changing DP or CP changes how many independent token
  shards contribute to each synchronized count.
- `num_ga_microbatches`: changes how much of the optimizer step uses partial
  versus fuller balance statistics.
- microbatch order within GA: because the method is online, earlier
  microbatches see less global context than later ones.
- data sharding and rank/domain layout: domain-homogeneous microbatches can
  produce different router gradients depending on which domains land together
  across ranks and GA order.
- loss normalization and DDP gradient averaging: implementation mistakes here
  can make the effective aux-loss weight change with DP/CP size.
- local compute imbalance: global balance permits local imbalance so experts can
  specialize; dropless routing can therefore see throughput changes even when
  global counts are balanced.

For experiments and run configs, log or derive the balance batch size/scope
alongside `lb_loss_weight`. Treat these as part of the training recipe:

```text
balance group
local microbatch tokens
GA microbatches
DP/CP size
data order/sharding
global LBL weight
optional tiny local LBL weight
```

## Runtime Overhead

The online global LBL overhead is small in bytes but potentially visible in
latency.

Per routed router forward:

```text
one all-reduce of shape [num_experts]
one local sum/reduction over router probabilities
one small vector accumulation
```

Let:

```text
L = number of MoE layers on the local PP stage
M = gradient-accumulation microbatches per optimizer step
E = number of routed experts
B = bytes per count element, usually 4 for fp32
```

Then Phase 1 adds roughly:

```text
count_allreduces_per_step = L * M
payload_bytes_per_step = L * M * E * B
unhidden_latency ~= L * M * measured_allreduce_latency([E])
```

Example:

```text
L = 16 local MoE layers
M = 8 microbatches
E = 64 experts
B = 4 bytes

count_allreduces_per_step = 128
payload_bytes_per_step = 128 * 64 * 4 = 32 KiB
```

The cost is not bandwidth. The cost is launching and synchronizing many tiny
collectives. Under PP, each stage only pays for the MoE layers it owns, but the
collectives still happen on that stage's `dense_dp_cp_group`.

Minimization rules:

- all-reduce only hard expert counts `[E]`
- never all-reduce router scores or probabilities `[tokens, E]`
- reuse existing `batch_size_per_expert`; do not recompute counts from top-k
  indices unless we need a different mask semantics
- use the smallest correct group, `dense_dp_cp_group`, never `dist.WORLD`
- avoid adding per-router metric all-reduces
- keep per-router count buffers allocated and mutate them in place
- guard activation checkpoint recompute so the counter is not advanced twice

Potential optimizations after the synchronous version is correct:

- use async all-reduce for the counts and wait only before the aux loss needs
  the result
- overlap count all-reduce with shared-expert or routed-expert work where
  possible
- combine counts for multiple routers into one stacked `[L, E]` all-reduce only
  if profiling shows small-collective launch latency dominates

The exact final-window global LBL alternatives are much more expensive:

```text
delayed backward:
  high activation memory

no-grad prepass:
  extra routing/model work

retained graph plus aux backward:
  high memory and complicated PP ordering
```

Those should not be the first implementation.

## Interface Changes

Minimum config/interface changes:

```python
MoERouterConfigV2(
    ...,
    lb_loss_weight=...,
    lb_loss_granularity=MoELoadBalancingLossGranularity.global_batch,
)
```

Optional clearer naming:

```python
lb_loss_granularity=MoELoadBalancingLossGranularity.global_aux_loss
```

New runtime wiring:

```python
router.apply_global_load_balance_group(dense_dp_cp_group)
```

or:

```python
model.apply_router_aux_loss_group(dense_dp_cp_group)
```

Metrics can reuse the existing names initially:

```text
load balancing loss
load balancing loss unscaled
```

but it may be useful to add a more specific metric for clarity:

```text
global load balancing loss
global load balancing loss unscaled
```

## Implementation Sketch

Phase 1 synchronous pseudo-code inside `MoERouterV2.compute_aux_loss()` or a
helper it calls:

```python
def global_load_balancing_loss_online(
    scores,
    batch_size_per_expert,
    *,
    top_k,
    num_experts,
    alpha,
    group,
):
    current_counts = batch_size_per_expert.detach().to(torch.float32).clone()
    if group is not None and group.size() > 1:
        dist.all_reduce(current_counts, op=dist.ReduceOp.SUM, group=group)

    self.global_tokens_per_expert += current_counts
    self.global_lb_steps += 1

    averaged_counts = self.global_tokens_per_expert / self.global_lb_steps
    total_tokens = current_counts.sum().clamp_min(1.0) / top_k

    local_prob_sum = scores.float().sum(dim=(0, 1))
    loss = (
        alpha
        * num_experts
        * (averaged_counts.detach() * local_prob_sum).sum()
        / (top_k * total_tokens * total_tokens)
    )
    return loss
```

This sketch omits gradient scaling needed for OLMo's DDP reduction convention.
Before landing, compare a one-rank baseline to multi-rank DP/CP runs and adjust
only if the router-weight gradient scale changes.

Phase 1.5 async overlap sketch:

```python
# In router forward, after batch_size_per_expert is available:
current_counts = batch_size_per_expert.detach().to(torch.float32).clone()
work = None
if group is not None and group.size() > 1:
    work = dist.all_reduce(
        current_counts,
        op=dist.ReduceOp.SUM,
        group=group,
        async_op=True,
    )

aux_loss_info = (
    scores,
    logits,
    batch_size_per_expert,
    batched_batch_size_per_expert,
    loss_div_factor,
    current_counts,
    work,
)

# In compute_aux_loss:
if work is not None:
    work.wait()
# current_counts is now globally reduced.
```

The async version should update `global_tokens_per_expert` only in the
non-recompute logical forward. If recompute can reach this path, it needs a
snapshot/reuse mechanism or must fail closed.

Token-weighted accumulator option for variable valid-token counts:

```text
global_tokens_per_expert += current_counts
global_token_count += current_counts.sum() / top_k
running_freq = global_tokens_per_expert / (top_k * global_token_count)
```

This is better for padding/variable-token microbatches, but it is not a literal
Megatron match. Treat it as an OLMo improvement option and validate gradients
against equal-token and variable-token cases.

## Tests

Unit tests:

- single rank: `global_batch` first microbatch equals `local_batch` when group
  size is 1
- multi-rank DP: all ranks' global count trackers have the same sum after each
  microbatch
- CP: global counts include all CP shards
- PP: group excludes ranks from other PP stages
- EP: global counts use `[num_global_experts]` router counts, not local expert
  shard counts
- EP + CP: count reduction group is dense DP x CP, not EP-DP or EP-MP
- PP + CP: count reduction remains PP-stage-local while including CP shards
- accumulation: after two microbatches, `global_lb_steps == 2` and counts have
  accumulated
- reset: after `post_batch()` or explicit reset, `global_lb_steps == 0` and
  counts are zero
- gradients: compare single-rank baseline to DP/CP variants for expected
  gradient scale

Useful invariant:

```text
global_tokens_per_expert.sum()
  == global_lb_steps * top_k * total_tokens_per_microbatch
```

for fixed-size no-padding microbatches.

With masks/padding:

```text
global_tokens_per_expert.sum()
  == top_k * sum_seen_valid_tokens_across_group
```

Integration/smoke tests:

- no EP, DDP MoE local path
- sync EP
- rowwise no-sync EP
- CP + synced EP
- CP + rowwise no-sync EP
- PP + one of the current EP paths

Activation-checkpointing tests should verify the global counter is not advanced
by recompute.

Profiling checks:

- compare local-batch LBL, synchronous global LBL, and async global LBL
- count NCCL all-reduces per optimizer step
- verify the added count all-reduces have payload `[num_experts]`
- measure router forward time and `_attach_routed_aux_loss()` time
- measure whether async all-reduce overlaps with routed/shared expert work
- measure MoE dispatch/all-to-all time separately from global LBL count sync
- track local load imbalance and step time, since global LBL can permit more
  local imbalance even when global counts are balanced

## Open Questions

1. Naming:

   Use `global_batch` for user friendliness, or `global_aux_loss` for Megatron
   compatibility?

2. Gradient scaling:

   Does OLMo's `MultiGroupDDP` average or sum the router gradients over
   `dense_dp_cp_group` in the exact way this local-contribution formula expects?
   Validate before merging.

3. Variable token counts:

   Megatron's online average divides counts by `ga_steps`, which is exact for
   equal-token microbatches and approximate for variable-token microbatches.
   If variable token counts matter, prefer a token-weighted accumulator:

   ```text
   accumulated_counts / accumulated_tokens
   ```

   instead of simple count averaging by step.

4. Recompute:

   Should global LBL fail closed with router recompute first, or should the
   first implementation include snapshotting averaged counts into aux-loss
   metadata?

5. Async overlap interface:

   If Phase 1.5 is implemented, should `aux_loss_info` carry a raw
   `dist.Work` handle, or should the router expose a small typed object that
   owns the reduced-count tensor, work handle, and recompute/snapshot state?
   Prefer a typed object if the interface starts growing beyond one optional
   handle.

6. Metrics:

   Should global LBL reuse existing `load balancing loss` metric names or expose
   separate `global load balancing loss` names from day one?

   Also log enough information to reconstruct the effective balance scope:

   ```text
   dense_dp_cp_group size
   local valid tokens per microbatch
   GA microbatch index / count
   accumulated valid tokens seen by the global LBL buffer
   ```

## Recommended First Landing

Implement Phase 1 Megatron-style online global LBL first:

```text
granularity:
  global_aux_loss or global_batch

group:
  dense_dp_cp_group

collective:
  synchronous all-reduce of [num_experts] counts inside compute_aux_loss

state:
  per-router runtime count accumulator and step counter

reset:
  after complete train batch / optimizer accumulation window

metrics:
  reuse existing metric aggregation; no per-router metric all-reduces

exact final-window global LBL:
  not in first landing

deferred per-microbatch stacked all-reduce:
  not in first landing
```

This gives global DP/CP-aware balancing without changing the train-loop
backward schedule.

After Phase 1 is correct, profile it. If tiny collective latency is visible,
Phase 1.5 should start the count all-reduce in router forward and wait during
aux-loss attachment. Only consider a Phase 2 stacked `[num_layers, num_experts]`
all-reduce after profiling shows that per-router collectives dominate.
