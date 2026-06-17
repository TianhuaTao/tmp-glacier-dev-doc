# DDP Model Topology And Residual Slots

Date: 2026-06-13

Status: active design.

## Purpose

This note proposes a way to let OLMoE-style transformer MoE models, Qwen-like
hybrid-attention MoE models, and Nemotron-like Mamba/hybrid MoE models share the
same OLMo-owned DDP training stack without pretending they have the same block
topology.

The main design point is:

```text
Keep "block" as the scheduling/checkpoint/PP unit.
Expose DDP training topology through an explicit model manifest.
Use residual slots as a lower-level internal composition idea, not as the
first global scheduling abstraction.
```

This is deliberately not a proposal to make FSDP generic over these models. FSDP
can stay the dense-model path. The problem here is the OLMo-owned
MultiGroupDDP/MoE stack.

## Current Situation

### OLMoE And Qwen

OLMoE and Qwen fit the existing MoE V2 fused-transformer block shape:

```text
Transformer block N
  residual slot 1:
    norm -> sequence mixer -> residual

  residual slot 2:
    norm -> MoE feed-forward -> residual
```

For Qwen 3.5/3.6 MoE, the first slot alternates between FLA-backed
`GatedDeltaNet` linear attention and full attention, but the second slot is
still an MoE feed-forward in every layer. Therefore Qwen can be represented as:

```text
MoEFusedV2Transformer
  blocks.{i}: MoEFusedV2TransformerBlock
    attention = GatedDeltaNet or Attention
    routed_experts_router = MoERouterV2
    routed_experts = RoutedExperts
    shared_experts_router = MoERouterV2
    shared_experts = SharedExperts
```

That is a good fit for the current MoE V2 training stack.

### Nemotron

Nemotron 3 Nano MoE follows a different outer topology. Its Hugging Face
configuration is a hybrid stack of one-operation residual blocks:

```text
blocks.0:  norm -> Mamba-2 -> residual
blocks.1:  norm -> MoE     -> residual
blocks.2:  norm -> Mamba-2 -> residual
blocks.3:  norm -> Attention -> residual
...
```

The MoE block is not the second slot of a transformer block. It is its own block
in the model sequence.

If we forced this into `MoEFusedV2TransformerBlock`, a Mamba block would become:

```text
norm -> Mamba-2 -> residual
norm -> MoE     -> residual
```

and an attention block would become:

```text
norm -> Attention -> residual
norm -> MoE       -> residual
```

That would change the model depth, residual structure, norm placement,
checkpoint keys, and weight mapping. It would no longer be Nemotron.

The current implementation compromise is:

```text
NemotronBlock
  one residual operation: Mamba-2, Attention, or NemotronMoE

NemotronMoE
  uses MoERouterV2, RoutedExperts, SharedExperts, and grouped-mm dispatch
```

This gives us shared MoE internals while preserving Nemotron's outer model
semantics.

## Problem

The current MoE V2 stack mixes together several concepts:

```text
semantic block:
  what the model architecture says one layer/block means

scheduling block:
  the PP/checkpoint/activation lifetime unit

MoE unit:
  router, routed experts, shared experts, dispatch/combine, aux metrics

DDP reduction family:
  which process group reduces which parameter

TBO-capable block:
  a specific two-slot fused MoE transformer block shape
```

This was tolerable when the main target was OLMoE, where all of those concepts
roughly pointed to `MoEFusedV2TransformerBlock`. Qwen still mostly works under
that assumption. Nemotron breaks it.

The tempting response is to introduce a universal "residual operation" sequence
and make the whole model a flat list of slots. That is architecturally clean,
but it is too large as a first move. Many systems currently interact with the
concept of a block/layer:

- pipeline parallel partitioning
- block index and checkpoint key naming
- activation checkpointing
- TBO scheduling
- EP setup and prewarm
- FP8 cache discovery
- optimizer grouping
- aux loss and metric collection
- `post_batch()` hooks
- debug logs and train script overrides

Changing the global unit from block to slot would make all of those systems
reason about a new topology at once.

## Design Goal

Support models in the DDP MoE stack by what they expose, not by which concrete
block class they use.

The target should be:

```text
OLMoE/Qwen:
  keep using MoEFusedV2TransformerBlock
  keep TBO support where the block shape is known

Nemotron:
  keep one-operation hybrid blocks
  expose its standalone MoE blocks to the same DDP/MoE machinery
  initially do not claim TBO support

Train module / DDP / optimizer:
  consume a topology manifest
  stop assuming every MoE-capable model is MoEFusedV2Transformer
```

## Non-Goals

- Do not rewrite PP around residual slots in the first pass.
- Do not make TBO support arbitrary residual-slot graphs in the first pass.
- Do not make FSDP handle MoE expert placement.
- Do not require dense models to adopt the MoE topology manifest.
- Do not force Nemotron's outer block layout to mimic Qwen/OLMoE.

## Core Abstractions

### Train Block

A train block is the stable scheduling unit. It maps to `blocks.{i}` and should
remain the unit used by PP partitioning, checkpoint keys, block-level activation
checkpointing, and layer-indexed logging.

Sketch:

```python
@dataclass(frozen=True)
class TrainBlockSpec:
    name: str                 # "blocks.17"
    index: int
    module: nn.Module
    kind: str                 # "fused_transformer_moe", "mamba", "attention", "standalone_moe"
    is_moe: bool
    supports_pp: bool
    supports_tbo: bool
    supports_ep: bool
```

Examples:

```text
Qwen blocks.7:
  kind = fused_transformer_moe
  is_moe = true
  supports_pp = true
  supports_tbo = true
  supports_ep = true

Nemotron blocks.7, if Mamba:
  kind = mamba
  is_moe = false
  supports_pp = true
  supports_tbo = false
  supports_ep = false

Nemotron blocks.8, if MoE:
  kind = standalone_moe
  is_moe = true
  supports_pp = true
  supports_tbo = false initially
  supports_ep = true when EP application is implemented
```

### MoE Unit

A MoE unit is the part of a block that owns routing and expert computation.
In Qwen it lives inside a fused transformer block. In Nemotron it is the single
operation inside a standalone MoE block.

Sketch:

```python
@dataclass(frozen=True)
class MoEUnitSpec:
    name: str
    parent_block_name: str
    router: MoERouterV2
    routed_experts: RoutedExperts
    shared_experts: SharedExperts | None
    shared_router: MoERouterV2 | None
    dispatch_kind: str
    supports_ep: bool
    supports_tbo: bool
    supports_rowwise_fp8: bool
```

Examples:

```text
Qwen:
  name = "blocks.7.feed_forward_moe"
  parent_block_name = "blocks.7"
  router = blocks.7.routed_experts_router
  routed_experts = blocks.7.routed_experts
  shared_experts = blocks.7.shared_experts
  shared_router = blocks.7.shared_experts_router

Nemotron:
  name = "blocks.8.attention"
  parent_block_name = "blocks.8"
  router = blocks.8.attention.routed_experts_router
  routed_experts = blocks.8.attention.routed_experts
  shared_experts = blocks.8.attention.shared_experts
  shared_router = None
```

The name `blocks.8.attention` is awkward but matches the current
`TransformerBlockBase` convention where a block's main operation is stored as
`attention`. The topology manifest lets downstream code avoid relying on that
attribute name.

### Parameter Family

The DDP wrapper and optimizer need to know which process group owns a parameter.
Today this is inferred from EP tagging and module traversal. A topology manifest
can make the same fact explicit without removing the existing tags.

Sketch:

```python
class ParamFamily(StrEnum):
    dense = "dense"
    expert = "expert"
    fp8_logical_expert = "fp8_logical_expert"

@dataclass(frozen=True)
class ParamSpec:
    name: str
    parameter: nn.Parameter
    family: ParamFamily
    owner: str                # block or MoE unit name
    reduce_domain: str        # "dense_dp_cp" or "ep_dp"
```

The DDP stack still decides concrete process groups from the train module's
mesh, but the model tells the stack which parameters are dense versus expert.

### DDP Model Topology

This is the central abstraction. A DDP-trainable model exposes the topology
that MultiGroupDDP, the MoE optimizer, and the train module need.

Sketch:

```python
class DDPModelTopology(Protocol):
    def iter_train_blocks(self) -> Iterable[TrainBlockSpec]: ...

    def iter_moe_units(self) -> Iterable[MoEUnitSpec]: ...

    def iter_param_specs(self) -> Iterable[ParamSpec]: ...

    def apply_pp(self, pp_mesh: DeviceMesh, **kwargs) -> None: ...

    def apply_cp(self, cp_mesh: DeviceMesh, **kwargs) -> None: ...

    def apply_ep(self, ep_mesh: DeviceMesh, **kwargs) -> None: ...

    def apply_ddp(self, ddp_plan: "MultiGroupDDPPlan") -> nn.Module: ...

    def refresh_rowwise_fp8_cache(self) -> None: ...

    def post_batch(self, dry_run: bool = False) -> None: ...

    def post_optim_step(self) -> None: ...

    def compute_aux_losses(self) -> dict[str, torch.Tensor]: ...

    def compute_metrics(self) -> dict[str, Any]: ...
```

This is intentionally broader than a PyTorch `nn.Module` interface but narrower
than a full train module. It describes how a model participates in the DDP MoE
runtime.

## Residual Slots

Residual slots are still useful, but they should start as an internal
composition concept.

A slot is:

```text
norm -> operation -> residual merge
```

Sketch:

```python
@dataclass
class ResidualSlotConfig:
    norm: LayerNormConfig
    op: SequenceMixerConfig | MoEFeedForwardConfig | DenseMLPConfig
    residual_policy: ResidualPolicy
```

With slots, Qwen can be described as:

```text
Composite block:
  slot 1: GatedDeltaNet or Attention
  slot 2: MoEV2FeedForward
```

Nemotron can be described as:

```text
Block 0:
  slot 1: Mamba-2

Block 1:
  slot 1: MoEV2FeedForward

Block 2:
  slot 1: Mamba-2

Block 3:
  slot 1: Attention
```

The slot abstraction becomes necessary after Nemotron-like reductions because
MoE is no longer always the second half of a transformer layer. It is sometimes
a standalone residual operation. But slots should not replace blocks as the
global training scheduler unit yet.

## Why Slots Should Not Be The First Scheduling Unit

PP, TBO, and checkpointing have strong assumptions about layer/block identity.
If slots become the global unit immediately, then a Qwen layer with two slots
could become two PP layers while a Nemotron Mamba block remains one PP layer.
That might eventually be useful, but it changes too much at once:

```text
checkpoint keys:
  blocks.7 -> slots.14/15?

PP partitioning:
  balance by block count or slot count?

TBO:
  overlap across which slot boundaries?

activation lifetime:
  leases sized by block schedule or slot schedule?

block_idx-dependent init:
  use original architectural block index or slot index?
```

The safer rule is:

```text
Blocks stay the scheduling unit.
Slots describe block internals.
The DDP topology manifest exposes MoE units independently of block shape.
```

## DDP Stack Versus FSDP

This design is for the OLMo-owned DDP stack.

The key reason is that MoE models need per-parameter reduction domains:

```text
dense parameters:
  reduce over dense DP, or dense DP x CP

expert parameters:
  shard over EP_MP
  reduce over EP_DP
```

FSDP is a different policy: it shards parameters and all-gathers for compute.
That is reasonable for many dense models. It is usually a bad fit for routed
experts because expert compute per token is sparse while expert weights are
large. The existing MoE V2 path therefore uses expert parallelism for expert
placement and MultiGroupDDP for gradient reduction.

The proposed topology manifest makes that DDP contract less coupled to
`MoEFusedV2TransformerBlock`. It does not ask FSDP to understand these hybrid
MoE topologies.

## Capability Matrix

The topology manifest should make feature support explicit.

Initial target:

| Model family | Block shape | DDP stack | EP | TBO | PP | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| OLMoE | fused attention + MoE | yes | yes | yes | yes | Current main path. |
| Qwen 3.5/3.6 MoE | fused linear/full attention + MoE | yes | yes | yes | yes | Fits `MoEFusedV2TransformerBlock`; FLA-backed linear attention is acceptable. |
| Nemotron 3 Nano MoE | one-op Mamba/attention/MoE blocks | target yes | target yes | no initially | yes by block | MoE units share MoE V2 internals; outer topology stays custom. |
| Dense transformer | dense transformer blocks | not required | no | no | yes | Can remain on existing dense/FSDP-oriented path. |

Important distinction:

```text
is_moe = true
  means the block has a MoE unit and participates in aux loss / expert metrics.

supports_tbo = true
  means the block has the specific fused transformer MoE shape that the current
  TBO code knows how to overlap.
```

Nemotron MoE blocks can be `is_moe=True` without claiming `supports_tbo=True`.

## Proposed Phases

### Phase 0: Current Stabilization

Current state:

- Qwen uses `MoEFusedV2TransformerBlock`.
- Qwen linear attention uses the existing FLA-backed `GatedDeltaNet`.
- Nemotron keeps custom one-operation blocks.
- Nemotron MoE uses `MoERouterV2`, `RoutedExperts`, and `SharedExperts`.
- `moe_permute_no_compile()` / `moe_unpermute_no_compile()` have an OLMo-owned
  torch fallback when Transformer Engine permutation functions are unavailable.

This is enough for correctness and checkpoint conversion. It does not yet make
Nemotron a first-class MoE V2 DDP train-module model.

### Phase 1: Extract A Reusable MoE Feed-Forward Unit

Factor the shared MoE pieces into a module that is not tied to
`MoEFusedV2TransformerBlock`.

Possible name:

```text
MoEV2FeedForward
```

Responsibilities:

- own or reference `MoERouterV2`
- own or reference `RoutedExperts`
- own or reference optional `SharedExperts` and shared router
- select local/EP dispatch path
- expose aux losses and metrics
- expose FP8 cache hooks
- expose `apply_ep()`

`MoEFusedV2TransformerBlock` would keep its existing public behavior but
delegate its MoE slot to this unit.

`NemotronMoE` would either become this unit configured with `relu2`, static
score correction bias, grouped top-k, and no shared router, or wrap this unit.

### Phase 2: Add Topology Manifests

Implement model/block methods that expose train blocks and MoE units.

Low-risk starting point:

```python
class TransformerBlockBase:
    def iter_moe_units(self) -> Iterable[MoEUnitSpec]:
        return ()

    @property
    def supports_tbo(self) -> bool:
        return False
```

Then:

```text
MoEFusedV2TransformerBlock.iter_moe_units()
  yields one fused transformer MoE unit
  supports_tbo = true when its current constraints are met

NemotronBlock.iter_moe_units()
  yields one unit only when kind == "moe"
  supports_tbo = false
```

At model level:

```python
def iter_train_blocks(self):
    for idx, block in self.blocks.items():
        yield TrainBlockSpec(...)

def iter_moe_units(self):
    for block in self.blocks.values():
        yield from block.iter_moe_units()
```

The first implementation can be mostly adapters around existing modules.

### Phase 3: Teach The DDP Train Module To Consume The Manifest

Replace hard assumptions like:

```text
model is MoEFusedV2Transformer
block is MoEFusedV2TransformerBlock
all MoE blocks support the same hooks
```

with:

```text
model exposes DDPModelTopology
for each MoEUnitSpec, apply EP / collect aux metrics / refresh FP8 cache
for each TrainBlockSpec, decide PP placement and TBO eligibility
```

The train module still owns setup order:

```text
build model parts
  -> PP split
  -> CP
  -> EP over MoE units
  -> weight init / prewarm
  -> MultiGroupDDP wrapping
  -> optimizer
```

But it stops assuming there is only one model class that can participate.

### Phase 4: Restrict TBO To Known Block Shapes

Current TBO should remain an optimization for fused transformer MoE blocks.

The TBO planner should require:

```text
TrainBlockSpec.supports_tbo == true
MoEUnitSpec.supports_tbo == true
block kind == fused_transformer_moe
```

If a model has standalone MoE blocks, TBO should fail closed with a clear error:

```text
TBO currently supports fused transformer MoE blocks only.
Found standalone_moe block blocks.17.
```

This keeps Nemotron support from weakening Qwen/OLMoE TBO assumptions.

### Phase 5: Optional Slot-Level Scheduling

Only after the manifest path is stable should we consider slot-level PP/TBO.

Possible future uses:

- pipeline balance by residual slot rather than block
- overlap standalone MoE slots with neighboring Mamba/attention slots
- represent Qwen and Nemotron in one generic composite block implementation

This is a separate project. The first useful abstraction is the DDP topology
manifest, not a slot-level scheduler.

## Interface Details

### `iter_moe_units()`

This should be the main discovery path for:

- EP application
- router post-batch hooks
- aux losses
- load-balancing metrics
- FP8 expert-cache discovery
- expert parameter family discovery

It should replace scattered `isinstance(block, MoEFusedV2TransformerBlock)`
checks where the actual need is "find MoE units".

### `post_batch()`

Today, MoE routers may need `post_batch()` for auxiliary-loss-free load
balancing updates. The topology should make this unit-level:

```text
for unit in model.iter_moe_units():
    unit.post_batch(dry_run=dry_run)
```

For Qwen, this delegates through the fused block. For Nemotron, the standalone
MoE unit can update its router directly.

### Aux Losses And Metrics

Aux losses and metrics should also be gathered from units:

```text
for unit in model.iter_moe_units():
    losses += unit.router_aux_losses()
    metrics += unit.router_metrics()
```

This avoids assuming the router lives at:

```text
block.routed_experts_router
```

For Nemotron it currently lives at:

```text
block.attention.routed_experts_router
```

The manifest hides that difference.

### EP Application

EP should apply to MoE units, not to arbitrary blocks:

```text
for unit in model.iter_moe_units():
    if unit.supports_ep:
        unit.apply_ep(ep_mesh, ...)
```

This lets non-MoE Mamba and attention blocks remain ordinary dense replicated
modules.

### Parameter Family Discovery

The model can expose `iter_param_specs()` directly, or the DDP wrapper can keep
the current tag-based implementation and use `iter_moe_units()` to install tags
before wrapping.

Near-term recommendation:

```text
Keep EP parameter tags for compatibility.
Add topology specs for inspection and validation.
Move DDP process-group selection to specs later.
```

This avoids rewriting the DDP bucket builder at the same time as the model
topology changes.

## Checkpoint Naming

Keep current `blocks.{i}` naming.

Qwen:

```text
blocks.7.routed_experts_router.weight
blocks.7.routed_experts.w_up_gate
```

Nemotron:

```text
blocks.7.attention.routed_experts_router.weight
blocks.7.attention.routed_experts.w_up_gate
```

The topology manifest can expose logical names for training, but checkpoint
keys should keep matching module ownership. Renaming checkpoint keys solely for
conceptual uniformity would make conversion and parity harder.

## Open Questions

- Should `MoEV2FeedForward` own dispatch path selection directly, or should it
  continue delegating to block-level forward modules until EP support for
  standalone MoE is implemented?
- Should `shared_experts_router=None` mean "always include shared expert" or
  should shared expert weighting be represented as a small policy object?
- How should block-index-dependent init work if a block contains two slots?
  Current answer: keep using architectural block index. Do not introduce slot
  index into init yet.
- Should `supports_pp` be a block capability or a model capability? Current
  answer: both. Blocks should declare obvious unsupported cases; the model/PP
  planner validates the whole sequence.
- How much of this should be Python `Protocol` versus dataclass adapters? Near
  term, dataclass adapters around existing modules are easier to adopt.

## Recommended Next Step

Do not rewrite the train module first.

Start by adding read-only topology discovery:

```text
TransformerBlockBase.iter_moe_units()
MoEFusedV2TransformerBlock.iter_moe_units()
NemotronBlock.iter_moe_units()
Transformer.iter_train_blocks()
Transformer.iter_moe_units()
```

Then update metrics/post-batch/FP8 cache discovery to use those iterators where
the change is local and easy to verify.

Only after that should `MoEV2TransformerTrainModule` be generalized to accept a
broader "DDP topology model" instead of only `MoEFusedV2Transformer`.
