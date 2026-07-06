# MoE V2 Debugging Route

Date: 2026-05-12

## Purpose

This is the first-hour route for someone debugging MoE V2 code. It is not a
complete reading list. It is the shortest path to answer:

- Which runtime path am I on?
- Which component owns the behavior I am debugging?
- Which detailed note should I open next?

## First 10 Minutes

Read these in order:

1. `dev_notes/TOPIC_MAP.md`
2. `dev_notes/moe/v2_architecture_overview.md`
3. `dev_notes/moe/supported_modes.md`

Stop after the mode matrix long enough to identify the run:

```text
EP or no EP?
EP path: sync_1d, no_sync_1d, rowwise_nvshmem, or rowwise_wave?
BF16 or rowwise FP8?
TBO on or off?
PP on or off?
CP on or off?
OLMO_USE_OWN_SYMM_MEM=1 or 0?
```

Those answers decide which code path and notes matter.

## First Hour Route

Read this spine:

1. `dev_notes/moe/v2_architecture_overview.md`
2. `dev_notes/moe/train_module_orchestration.md`
3. `dev_notes/moe/ddp_model_topology_and_slots_design.md`
4. `dev_notes/moe/supported_modes.md`
5. `dev_notes/expert_parallel/forward_paths/moe_block_forward_paths.md`
6. `dev_notes/ddp/multigroup_ddp_backend.md`
7. `dev_notes/optimizer/moe_fused_v2_optimizer_state_layout.md`
8. `dev_notes/checkpointing/moe_fp8_save_memory_and_topology_portability.md`

Then branch by symptom.

## Branch By Symptom

Forward path confusion:

- `dev_notes/expert_parallel/forward_paths/moe_block_forward_paths.md`
- `OLMo-core/src/olmo_core/nn/moe/v2/block.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/model.py`

EP communication, hangs, or route movement:

- `dev_notes/expert_parallel/nvshmem/olmo_vs_torch_symmetric_memory.md`
- `dev_notes/expert_parallel/nvshmem/rowwise_dispatch_combine_get_put.md`
- `dev_notes/expert_parallel/nvshmem/bootstrap_world_and_teams.md`
- `dev_notes/expert_parallel/nvshmem/ibgda_put_source_memory_requirement.md`

TBO:

- `dev_notes/expert_parallel/forward_paths/moe_block_forward_paths.md`
- `dev_notes/expert_parallel/nvshmem/tbo_comm_stream_ordering.md`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_config.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_tbo_rowwise.py`

TBO is currently supported only with
`ExpertParallelConfig(path="rowwise_nvshmem", schedule="tbo")`.

Pipeline parallel:

- `dev_notes/pipeline_parallel/interleaved_1f1b/runtime_notes.md`
- `dev_notes/pipeline_parallel/bugs/pp_rowwise_dispatch_buffer_lifetime_bug.md`
- `dev_notes/expert_parallel/nvshmem/symmetric_buffer_lifetime_leases.md`
  when changing recompute, shared slots, FP8 capacity, or PP schedule shape.

Context parallel:

- `dev_notes/moe/context_parallel.md`
- `OLMo-core/src/olmo_core/train/train_module/transformer/moe_train_module.py`
- `OLMo-core/src/olmo_core/nn/transformer/model.py`
- `OLMo-core/src/olmo_core/train/train_module/transformer/pipeline/pipeline_schedule.py`

Model topology beyond OLMoE/Qwen fused transformer MoE blocks:

- `dev_notes/moe/ddp_model_topology_and_slots_design.md`
- `OLMo-core/src/olmo_core/nn/moe/v2/qwen.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/nemotron.py`

Rowwise FP8:

- `dev_notes/fp8/mxfp8_scale_rounding.md`
- `dev_notes/fp8/mxfp8_linear_attention_projections.md`
- `dev_notes/fp8/rowwise_ep/ep_no_tbo_assessment.md`
- `dev_notes/fp8/rowwise_ep/fused_autograd.md`
- `dev_notes/fp8/rowwise_ep/unwritten_capacity_rows.md`
- `dev_notes/fp8/moe_expert_params_fp8_only_plan.md`
- `dev_notes/fp8/kernels/two_chunk_mxfp8_quantization.md`

Gradient reduction:

- `dev_notes/ddp/multigroup_ddp_backend.md`
- `OLMo-core/src/olmo_core/nn/parallel/distributed.py`

Optimizer state or checkpointing:

- `dev_notes/optimizer/moe_fused_v2_optimizer_state_layout.md`
- `dev_notes/checkpointing/moe_fp8_save_memory_and_topology_portability.md`
- `OLMo-core/src/olmo_core/optim/moe_optimizer.py`
- `OLMo-core/src/olmo_core/train/train_module/transformer/moe_train_module.py`

## Fast Code Map

Core orchestration:

- `OLMo-core/src/olmo_core/train/train_module/transformer/moe_train_module.py`

Model and forward dispatch:

- `OLMo-core/src/olmo_core/nn/ddp/model.py`
- `OLMo-core/src/olmo_core/nn/ddp/block.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_config.py`

Forward implementations:

- `OLMo-core/src/olmo_core/nn/moe/v2/no_ep.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_sync_1d.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_1d.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_rowwise_wave.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_tbo_rowwise.py`

`rowwise_wave` is the Python-level expert-major wave backend. It is distinct
from the removed OLMo-owned MegaMoE megakernel experiment, whose notes now live
only as history under `tasks/archived/`.

Distributed plumbing:

- `OLMo-core/src/olmo_core/nn/parallel/distributed.py`
- `OLMo-core/src/olmo_core/optim/moe_optimizer.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_buffers.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/comm.py`

## Debugging Rule

If a note and the code disagree, trust the code and update the note. The mode
matrix is intentionally a snapshot because this area changes quickly.
