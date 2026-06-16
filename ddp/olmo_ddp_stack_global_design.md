# OLMo DDP Stack Global Design

Date: 2026-06-16

Status: active design, implementation in progress.

## Goal

Promote the MoE V2 DDP stack into the OLMo-owned DDP stack without making it a
child of the FSDP-oriented `Transformer` stack.

The DDP stack should own DDP, EP, PP, CP, TBO, expert-aware optimizer state, and
future dense-DDP work through its own public model and train-module surface:

```text
OLMoDDPTrainModule
OLMoDDPModel
OLMoDDPTransformerBlock
```

The old MoE V2 names remain compatibility aliases, but new code should use the
DDP names.

## Stack Boundary

The existing `Transformer` and `TransformerTrainModule` remain the FSDP-oriented
stack. Their old torch DDP / `replicate()` path is disabled.

`OLMoDDPTrainModule` should accept DDP-stack models, currently
`OLMoDDPModel`, not arbitrary dense `Transformer` instances. Dense training can
move into the DDP stack later by building dense-capable DDP blocks/models rather
than by reusing the FSDP model contract.

## Canonical Names

```text
MoEFusedV2Transformer       -> OLMoDDPModel
MoEFusedV2TransformerConfig -> OLMoDDPModelConfig

MoEV2TransformerTrainModule       -> OLMoDDPTrainModule
MoEV2TransformerTrainModuleConfig -> OLMoDDPTrainModuleConfig

MoEFusedV2TransformerBlock       -> OLMoDDPTransformerBlock
MoEFusedV2TransformerBlockConfig -> OLMoDDPTransformerBlockConfig

MoEFusedV2Optimizer       -> OLMoDDPOptimizer
MoEFusedV2OptimizerConfig -> OLMoDDPOptimizerConfig
```

Compatibility aliases are identity aliases. The old names should continue to
load existing scripts and serialized `_CLASS_` config paths.

## Model Families

| Family | Model class | Block class | Notes |
| --- | --- | --- | --- |
| OLMo MoE | `OLMoDDPModel` | `OLMoDDPTransformerBlock` | Main target of the DDP stack. |
| Qwen 3 MoE | `OLMoDDPModel` | `OLMoDDPTransformerBlock` | Full-attention MoE block shape. |
| Qwen 3.5/3.6 MoE | `OLMoDDPModel` | `OLMoDDPTransformerBlock` | Linear-attention or full-attention first slot, MoE second slot. |
| GPT-OSS MoE | `OLMoDDPModel` | `OLMoDDPTransformerBlock` | Sliding/full attention variants with MoE feed-forward. |
| Nemotron hybrid | `OLMoDDPModel` target | `NemotronBlock` | Different outer topology: each block is one residual operation. |

The important split is model-level ownership versus block topology:

- `OLMoDDPModel` should become the DDP-stack model shell and orchestration
  point.
- `OLMoDDPTransformerBlock` should own the two-slot transformer block shape
  used by OLMo/Qwen/GPT-OSS MoE models and later dense DDP variants.
- `NemotronBlock` should stay separate because Nemotron's Mamba/attention/MoE
  operations are standalone residual blocks, not slots inside a transformer MoE
  block.

## Block Topology

`OLMoDDPTransformerBlock` is the canonical transformer-style DDP block. The
target shape is one class that can represent shared-only dense or routed MoE
feed-forward behavior:

```text
slot 1: norm -> sequence mixer -> residual
slot 2: norm -> shared-only MLP or routed/shared MoE -> residual
```

Dense DDP blocks use the shared-expert family rather than the FSDP stack's
`FeedForward` module:

```text
routed_experts = None
shared_experts = SharedExpertsConfig(num_experts=1, ...)
shared_experts_router = None
```

In this shape `OLMoDDPTransformerBlock.is_moe` means "has routed experts".
Shared-only dense blocks are DDP blocks, but not routed MoE blocks.

## Topology Manifest Direction

DDP training code should stop learning model topology only through
`isinstance(block, OLMoDDPTransformerBlock)`.

The preferred direction, expanded in
`/workspace/dev_notes/moe/ddp_model_topology_and_slots_design.md`, is:

```text
train block: scheduling/checkpoint/PP unit
MoE unit: router/expert/dispatch-combine unit
TBO unit: only blocks whose shape supports two-batch overlap
```

This allows OLMo/Qwen/GPT-OSS to use the transformer block directly while
Nemotron exposes standalone MoE blocks to the same DDP machinery without
pretending its outer architecture is transformer-slot based.

Current implementation exposes lightweight topology iterators on `OLMoDDPModel`:

```text
named_ddp_blocks()       all OLMo DDP transformer blocks
named_routed_blocks()    DDP blocks with routed experts
named_shared_blocks()    DDP blocks with shared experts
named_ep_no_sync_blocks() routed blocks using EP no-sync
named_fp8_blocks()       blocks exposing model-level FP8 stores
```

Model internals use these helpers for metrics, EP setup, FP8 cache/anchor
handling, post-batch hooks, and no-sync counts. This keeps shared-only dense
blocks visible to DDP/FP8 logic while keeping them out of routed EP/router
logic.

## Phased Implementation

1. Make DDP model, train-module, config, optimizer, and block names canonical.
2. Keep old MoE V2 names as aliases.
3. Move implementation files to DDP-owned modules where it reduces confusion.
4. Add topology discovery helpers such as train-block and MoE-unit iterators.
5. Generalize `OLMoDDPTransformerBlock` to support the shared-only dense path.
6. Move Nemotron onto the DDP model/train-module contract through the topology
   manifest, while preserving `NemotronBlock`.

## Open Edges

- The serialized enum names `TransformerType.moe_fused_v2` and
  `TransformerBlockType.moe_fused_v2` still exist as compatibility anchors.
- `OLMoDDPModel` still subclasses the existing `Transformer`; that is useful
  during migration but should not be treated as permission for
  `OLMoDDPTrainModule` to accept arbitrary `Transformer` models.
- Current MoE helpers still assume the transformer-style MoE block in many
  places. The topology manifest should reduce those hard dependencies before
  Nemotron is routed through the same train module.
