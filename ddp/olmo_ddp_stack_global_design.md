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
target shape is one class that can represent dense or MoE feed-forward behavior:

```text
slot 1: norm -> sequence mixer -> residual
slot 2: norm -> dense feed-forward or MoE feed-forward -> residual
```

The current implementation is still MoE-heavy and requires at least one of
`shared_experts` or `routed_experts`. The first refactor should rename the class
and config while preserving behavior. A later pass can make the dense
feed-forward path real.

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

## Phased Implementation

1. Make DDP model, train-module, config, optimizer, and block names canonical.
2. Keep old MoE V2 names as aliases.
3. Move implementation files to DDP-owned modules where it reduces confusion.
4. Add topology discovery helpers such as train-block and MoE-unit iterators.
5. Generalize `OLMoDDPTransformerBlock` to support a dense feed-forward path.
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
