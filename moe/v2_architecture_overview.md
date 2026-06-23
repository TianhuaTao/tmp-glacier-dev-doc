# MoE V2 Architecture Overview

Date: 2026-06-23

Status: current reference.

## Purpose

This is the front door for MoE V2 notes. It is a map, not a full design doc.
Use it to answer:

- What owns what?
- Which parallel group does this part use?
- Which detailed note should I read next?

## One-Screen Architecture

```text
train script config
  -> MoEV2TransformerTrainModule
      owns setup order, meshes, PP split, EP/DP application, dry run, prewarm

  -> MoEFusedV2Transformer
      owns model-level forward, TBO mode, block list, FP8 cache refresh hooks

  -> OLMoDDPTransformerBlock
      owns attention + router + shared experts + routed experts
      selects the MoE forward path for normal non-TBO forward

  -> RoutedExperts / SharedExperts
      own expert weights, grouped-mm compute, optional rowwise FP8 weight stores

  -> MultiGroupDistributedDataParallel
      owns gradient reduction for dense DP params and EP-DP expert params

  -> MoEFusedV2Optimizer
      owns fp32 main params, optimizer states, grad intake, copy-back, checkpoint state

  -> Trainer/DCP checkpointing
      owns save/load orchestration and persistence
```

As of 2026-06-13, Qwen 3.5/3.6 MoE still fits this fused transformer MoE block
shape. Its first residual slot can be FLA-backed `GatedDeltaNet` linear
attention or full attention, while its second residual slot is the normal MoE
feed-forward.

Nemotron 3 Nano MoE does not fit this block shape. It is a hybrid stack of
one-operation residual blocks:

```text
Mamba-2 block
MoE block
Mamba-2 block
Attention block
...
```

The current Nemotron implementation keeps that outer topology for checkpoint
and semantic parity, but its MoE block uses the shared MoE V2 internals:
`MoERouterV2`, `RoutedExperts`, `SharedExperts`, grouped-mm dispatch, and the
shared permute/unpermute helpers.

Read the active design note before generalizing the DDP stack beyond
`MoEFusedV2Transformer`:

- `dev_notes/moe/ddp_model_topology_and_slots_design.md`

## Main Code Pointers

| Layer | Main files |
| --- | --- |
| Train module | `OLMo-core/src/olmo_core/train/train_module/transformer/moe_train_module.py` |
| Model | `OLMo-core/src/olmo_core/nn/moe/v2/model.py` |
| Block | `OLMo-core/src/olmo_core/nn/ddp/block.py`; `OLMo-core/src/olmo_core/nn/moe/v2/block.py` is a compatibility import |
| Qwen model support | `OLMo-core/src/olmo_core/nn/moe/v2/qwen.py`, `OLMo-core/src/scripts/train/Qwen3-moe-dev-260612.py`, `OLMo-core/src/scripts/convert_qwen3_moe_hf_to_olmo.py` |
| Nemotron model support | `OLMo-core/src/olmo_core/nn/moe/v2/nemotron.py`, `OLMo-core/src/scripts/train/Nemotron3-nano-moe-dev-260613.py`, `OLMo-core/src/scripts/convert_nemotron3_nano_hf_to_olmo.py` |
| EP config | `OLMo-core/src/olmo_core/nn/moe/v2/ep_config.py` |
| Forward implementations | `OLMo-core/src/olmo_core/nn/moe/v2/no_ep.py`, `ep_sync_1d.py`, `ep_no_sync_1d.py`, `ep_no_sync_rowwise.py`, `ep_no_sync_tma_ibgda.py`, `ep_wave.py`, `ep_no_sync_tbo_rowwise.py` |
| Experts | `OLMo-core/src/olmo_core/nn/moe/v2/routed_experts.py`, `shared_experts.py` |
| DDP | `OLMo-core/src/olmo_core/nn/parallel/distributed.py` |
| Optimizer | `OLMo-core/src/olmo_core/optim/moe_optimizer.py` |
| Symmetric memory | `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_buffers.py`, `OLMo-core/src/olmo_core/kernels/olmo_symm_mem.py` |
| HF conversion/eval | `OLMo-core/src/olmo_core/nn/moe/v2/hf/` |

## Parallel Axes

MoE V2 uses separate axes for different jobs:

```text
PP
  pipeline stages; each rank owns one or more layer chunks

dense DP
  replicas for dense/non-EP parameters

CP
  context/sequence parallel axis; ranks share input instances and shard the
  sequence dimension

EP_MP
  expert-model-parallel axis; ranks own different expert shards

EP_DP
  replica axis for one EP_MP shard; optimizer/DDP reduce expert grads here
```

The usual mental model:

```text
dense params:
  replicated over dense DP x CP
  reduced over dense DP x CP

expert params:
  sharded over EP_MP
  replicated over EP_DP
  reduced over EP_DP
```

With CP, the MoE mesh folds dense DP x CP into EP_DP x EP_MP. This lets CP
ranks share the same EP workers instead of creating separate EP groups per CP
rank.

Current CP support should be read as correctness/topology support. It is not
throughput optimized yet: observed per-device FLOPs/MFU are low with CP enabled,
and the likely optimization space is communication overlap and bandwidth
pressure around Ulysses all-to-all plus MoE dispatch/combine.

PP can wrap these layouts by splitting layers across stages. PP rank membership
should not be confused with expert ownership.

Read next:

- `dev_notes/moe/context_parallel.md`

## Setup Lifecycle

The train module is the orchestrator. The high-level order is:

```text
build model parts
  -> apply PP split if PP is enabled
  -> apply CP if CP is enabled
  -> apply EP to MoE blocks/experts
  -> apply DP wrapper
  -> build optimizer
  -> run dry run / buffer prewarm
  -> train
```

Important consequences:

- `apply_ep()` marks expert-owned modules/params as EP-managed.
- `apply_dp()` wraps the model with `MultiGroupDistributedDataParallel`.
- EP no-sync rowwise paths need symmetric-memory setup and prewarm.
- FP8 caches/stores are discovered by model/block/expert helper methods, not by
  ordinary `named_parameters()` alone.

Read next:

- `dev_notes/moe/train_module_orchestration.md`

## Forward Path Choice

For ordinary non-TBO block forward, the block decides:

```text
no routed experts
  -> shared-only

routed experts, EP disabled
  -> no-EP local MoE

EP enabled, `block.ep.path == "sync_1d"` or eval mode
  -> sync 1D EP

EP enabled, `block.ep.path == "no_sync_1d"`
  -> no-sync 1D EP

EP enabled, `block.ep.path == "rowwise_nvshmem"`
  -> rowwise NVSHMEM EP

EP enabled, `block.ep.path == "rowwise_tma_ibgda"`
  -> experimental BF16 rowwise TMA/IBGDA EP

EP enabled, `block.ep.path == "wave_mega"`
  -> experimental BF16 forward-only wave/Mega EP
```

When model-level TBO is enabled, MoE blocks bypass the normal block
`forward()` dispatcher and use the dedicated rowwise-NVSHMEM TBO function.
`ExpertParallelConfig` rejects TBO for all paths except `rowwise_nvshmem`.

Read next:

- `dev_notes/moe/supported_modes.md`
- `dev_notes/expert_parallel/forward_paths/moe_block_forward_paths.md`

## Communication And Symmetric Memory

The current production direction for no-sync rowwise EP is:

```text
rowwise dispatch/combine
  -> OLMo-owned NVSHMEM-backed symmetric memory
  -> custom rowwise put/get kernels
```

The legacy no-sync 1D path uses Torch symmetric memory and
`torch.ops.symm_mem.all_to_all_vdev`.

Two experimental backend paths also exist:

- `rowwise_tma_ibgda`: opt-in BF16 rowwise transport replacement. It is
  benchmarkable and has smoke coverage, but it is not the default.
- `wave_mega`: BF16 forward-only/no-grad MegaMoE bring-up path. It is not a
  training backend until backward exists.

Read next:

- `dev_notes/expert_parallel/nvshmem/rowwise_dispatch_combine_get_put.md`
- `dev_notes/expert_parallel/nvshmem/olmo_vs_torch_symmetric_memory.md`
- `dev_notes/expert_parallel/nvshmem/bootstrap_world_and_teams.md`
- `dev_notes/expert_parallel/backends/nccl_vs_nvshmem.md`

## Gradient Reduction

MoE V2 does not use stock DDP for the whole model. It uses
`MultiGroupDistributedDataParallel` so different parameters reduce over
different groups:

```text
dense parameters
  -> dense DP x CP group when CP is enabled, otherwise dense DP group

expert-sharded parameters
  -> EP_DP group
```

This wrapper also owns the precision/buffer contract used by the optimizer:
FP32 accumulation buffers, bucket views, and hooks for logical FP8 weight-store
grads.

Read next:

- `dev_notes/ddp/multigroup_ddp_backend.md`
- `dev_notes/moe/ddp_model_topology_and_slots_design.md`

## Optimizer Ownership

`MoEFusedV2Optimizer` sees two parameter families:

```text
pg = "dp"
  dense/non-EP params

pg = "ep_dp"
  expert/EP-managed params and enabled FP8 weight stores
```

The optimizer owns:

- fp32 `main` params
- AdamW or Muon states
- per-step `main_grad`
- copy-back from optimizer main params to model/FP8 stores
- optimizer checkpoint state layout

Current optimizer states are DTensors per parameter. A future design may
concatenate states first and shard the flat buffer to avoid per-tensor
divisibility problems.

Read next:

- `dev_notes/optimizer/moe_fused_v2_optimizer_state_layout.md`

## FP8 In The Architecture

FP8 is layered into the rowwise EP path, not a separate top-level model type.

Today, rowwise FP8 mainly affects:

- expert weight caches/stores
- dispatch/combine q/scale payloads
- grouped-mm input/weight contracts
- FP8 logical weight discovery for DDP and optimizer
- checkpoint memory pressure because steady-state memory is tighter

Rowwise FP8 without TBO is usable for controlled runs. Rowwise FP8 with TBO
currently fails closed.

Read next:

- `dev_notes/fp8/rowwise_ep/ep_no_tbo_assessment.md`
- `dev_notes/fp8/rowwise_ep/fused_autograd.md`
- `dev_notes/fp8/rowwise_ep/unwritten_capacity_rows.md`
- `dev_notes/fp8/moe_expert_params_fp8_only_plan.md`

## Checkpointing

Checkpointing has two separate concerns:

```text
model weights
  load/save logical model state

optimizer states
  save/load fp32 main and moment states across DP/EP/PP topology changes
```

The recent FP8 save OOM was caused by checkpoint-time optimizer-state
materialization, not by the forward path itself. The immediate fix exposes EP
optimizer states to DCP as checkpoint-view DTensors that avoid full expert
materialization on GPU during save.

Read next:

- `dev_notes/checkpointing/moe_fp8_save_memory_and_topology_portability.md`

## Runtime Buffers And Lifetimes

EP no-sync rowwise uses symmetric-memory buffers for dispatch/combine. Some are
scratch. Some are autograd-visible payloads that must survive until backward.
The lease system protects those payloads, especially under PP where multiple
forwards can run before their matching backwards.

Read next:

- `dev_notes/expert_parallel/nvshmem/symmetric_buffer_lifetime_leases.md`
- `dev_notes/pipeline_parallel/bugs/pp_rowwise_dispatch_buffer_lifetime_bug.md`

## Pipeline Parallel Notes

MoE V2 can run under custom PP schedules. PP affects:

- which layers live on a rank
- when forwards/backwards happen
- how many rowwise symmetric buffers must be alive
- when DDP gradient reduction can safely happen
- how much P2P traffic overlaps compute

Read next:

- `dev_notes/pipeline_parallel/interleaved_1f1b/runtime_notes.md`
- `dev_notes/pipeline_parallel/1f1b_v/implementation_notes.md`

## If You Are Debugging

| Symptom/question | Start with |
| --- | --- |
| Which forward path am I running? | `expert_parallel/forward_paths/moe_block_forward_paths.md` |
| EP no-sync hangs or symmetric-memory setup fails | `expert_parallel/nvshmem/olmo_vs_torch_symmetric_memory.md` |
| Cross-node IBGDA rowwise hang | `expert_parallel/nvshmem/ibgda_put_source_memory_requirement.md` |
| FP8 save OOM or checkpoint peak | `checkpointing/moe_fp8_save_memory_and_topology_portability.md` |
| Wrong/inf Wgrad under PP rowwise | `expert_parallel/nvshmem/symmetric_buffer_lifetime_leases.md` |
| CP topology, folded EP, or CP parity confusion | `moe/context_parallel.md` |
| Dense vs expert grad reduction confusion | `ddp/multigroup_ddp_backend.md` |
| Optimizer state layout confusion | `optimizer/moe_fused_v2_optimizer_state_layout.md` |
| TBO/rowwise ordering issue | `expert_parallel/nvshmem/tbo_comm_stream_ordering.md` |

## What This Note Does Not Cover

This note intentionally avoids:

- route-map algorithms
- exact capacity/drop math
- FP8 kernel internals
- checkpoint rechunking algorithms
- PP schedule construction details

Those belong in the linked subsystem notes.
