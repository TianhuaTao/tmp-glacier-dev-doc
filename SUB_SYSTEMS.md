# MoE Training Subsystems

Date: 2026-05-12

Status: working framing.

This is a subsystem-level map for presenting the OLMo-core MoE training stack.
The goal is to name the major engineering systems, not every implementation
detail.

## Major Subsystems

1. **Configuration And Launch Surface**

   Train scripts, model-size recipes, mesh dimensions, feature flags, run-mode
   selection, CP/EP/PP topology choices, environment assumptions, and
   entry-point conventions.

2. **Train Module Orchestration**

   `MoEV2TransformerTrainModule` and future DDP-topology model entry points:
   model-part construction, setup order, mesh construction, PP split
   attachment, CP application, EP/DDP application, optimizer creation, dry run,
   prewarm, training/eval loop integration, and checkpoint hooks.

3. **MoE Model Architecture**

   Transformer/model/block definitions, Qwen-like fused transformer MoE blocks,
   Nemotron-like Mamba/attention/MoE hybrid blocks, dense vs MoE layer
   placement, router, shared experts, routed experts, parameter ownership
   annotations, DDP topology manifests, and model-level hooks needed by the
   training runtime.

4. **Multi-Group DDP Runtime**

   Custom DDP over dense DP and EP-DP groups, parameter-to-process-group
   routing, gradient buffers, FP32 gradient accumulation, bucket behavior, and
   interaction with pipeline/model-part boundaries.

5. **Expert Parallel Runtime**

   The large MoE execution runtime: no-EP, sync EP, no-sync EP, rowwise EP, TBO
   variants, routing-to-token movement, dispatch/combine paths, NCCL/NVSHMEM
   communication choices, shared-expert overlap, and stream ordering.

6. **Pipeline Parallel Runtime**

   PP layer/model-part split, schedules, rank completion order, scalar metric
   propagation, microbatch flow, and the ordering/lifetime constraints PP adds
   to EP, DDP, recompute, and symmetric-memory paths.

7. **Symmetric Memory Backend And Lifetime Management**

   OLMo-owned symmetric memory vs Torch symmetric memory, NVSHMEM bootstrap
   worlds/teams, symmetric buffers, prewarm, lifetime leases, dummy allocation
   padding, and future allocation planning.

8. **Optimizer And State Layout**

   `MoEFusedV2Optimizer`: FP32 main parameters, optimizer moments,
   sharded/replicated state layout, DTensor/checkpoint representation, gradient
   intake from DDP, copy-back to model parameters, and FP8 cache refresh.

9. **Precision And FP8 Runtime**

   BF16/FP32/FP8 ownership, FP8 expert stores/caches, MXFP8 kernels,
   quantization paths, rowwise FP8 execution, and remaining broad dtype-cast
   hacks that should become explicit precision policy.

10. **Activation Control**

    Activation checkpointing, recompute modes, checkpoint state tracking,
    saved-vs-scratch buffer decisions, CPU activation offload, BPipe-style
    offload of pipeline activations to peer ranks, activation-size logging for
    debugging, and interactions with MoE execution, EP communication, PP
    scheduling, compile, and symmetric-memory leases.

11. **torch.compile and Graph Execution**

    Compile modes, reduce-overhead behavior, CUDA graph constraints, graph-safe
    state tracking, and incompatibilities with checkpoint contexts, mutable
    caches, and Python-side runtime state.

12. **Checkpointing And Export**

    DCP save/load, topology portability, FP8 save-memory behavior, optimizer and
    model state serialization, and HF conversion/eval/inference paths.
