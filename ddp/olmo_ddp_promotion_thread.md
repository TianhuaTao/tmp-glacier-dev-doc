# OLMo DDP Promotion Thread

Date started: 2026-06-16

Status: Active implementation thread

## Purpose

Track the promotion of the MoE V2 DDP training stack into a broader OLMo DDP
stack:

```text
MoEFusedV2Transformer      -> OLMoDDPModel
MoEV2TransformerTrainModule -> OLMoDDPTrainModule
```

The goal is to let the DDP+EP+PP+CP stack become usable for DDP-stack models,
including future dense DDP models, without making the FSDP-oriented
`Transformer` model the DDP train-module input.

## Current Branches And Commits

Code repo: `/workspace/OLMo-core`

Working branch:

```text
tianhua/olmo-ddp
```

Baseline checkpoint before promotion:

```text
908da10bd Add OLMoE dev training scripts
```

First promotion commit:

```text
e9791b326 Promote MoE V2 DDP entry points
```

DDP model import-surface commit:

```text
1d62ed27e Add DDP model import surface
```

Dense model-side DDP contract commit:

```text
506915fd6 Add dense Transformer DDP apply hook
```

Corrective revert:

```text
88bc6d18b Revert "Add dense Transformer DDP apply hook"
```

Canonical DDP ownership commit:

```text
75383638f Make DDP train module canonical
```

Legacy Transformer DDP backend disable commit:

```text
67be6fd38 Disable legacy Transformer DDP backend
```

DDP config and optimizer naming commit:

```text
e8b185678 Promote DDP config and optimizer names
```

Train-module file ownership commit:

```text
cc9a3e35d Move DDP train module implementation to canonical file
```

DDP transformer-block naming and file ownership commit:

```text
1f1fb94ee Promote DDP transformer block names
```

DDP model file ownership commit:

```text
e71c47944 Move DDP model implementation to DDP package
```

Shared-only dense DDP block commit:

```text
81d65d09c Use shared-only DDP blocks for dense layers
```

DDP topology iterator commit:

```text
8b8a6afee Add DDP model topology iterators
```

DDP promotion checkpoint commit:

```text
7b7e36e1b Promote DDP training stack
```

## Critical Decisions

### 2026-06-16: Start With Additive Promotion

Decision: add `OLMoDDPModel`, `OLMoDDPTrainModule`, and
`OLMoDDPTrainModuleConfig` as promoted public names while keeping the old MoE V2
names importable.

Rationale:

- Existing train scripts and serialized config `_CLASS_` values rely on the
  old names.
- The MoE V2 implementation still contains MoE-specific assumptions, so a
  hard rename would overstate the current generality.
- New code can start depending on DDP-named entry points immediately.

### 2026-06-16: Old Config Builds New Train Module

Decision: `MoEV2TransformerTrainModuleConfig.build()` now returns
`OLMoDDPTrainModule`.

Rationale:

- Existing scripts can move onto the promoted runtime without changing config
  class names.
- Direct use of `MoEV2TransformerTrainModule` is still accepted for
  compatibility.

### 2026-06-16: Keep FSDP `Transformer` And OLMo DDP Models Separate

Decision: `OLMoDDPTrainModule` should not accept arbitrary dense
`Transformer` models. DDP training should use a dedicated DDP model base
surface, currently `OLMoDDPModel`. Future dense DDP models should be DDP-stack
models, not the existing FSDP-oriented `Transformer` class.

Rationale:

- The current `Transformer` path is primarily the FSDP/FSDP2 stack.
- Treating FSDP and OLMo-owned DDP as different stacks keeps model contracts
  explicit.
- Shared code should happen only where it is necessary and clean, such as
  small utilities or carefully factored topology helpers.

### 2026-06-16: Add A Non-MoE Import Surface For The Promoted Model

Decision: expose `OLMoDDPModel` through `olmo_core.nn.ddp` and lazy-export it
from `olmo_core.nn`.

Rationale:

- New callers should not have to import the promoted DDP model from
  `olmo_core.nn.moe.v2.model`.
- Keeping this as a bridge avoids moving the implementation before the model is
  actually generalized beyond MoE.
- Lazy top-level export avoids making `import olmo_core.nn` eagerly import the
  MoE V2 stack.

### 2026-06-16: Revert Dense `Transformer.apply_dp`

Decision: revert the dense `Transformer.apply_dp()` hook.

Rationale:

- It incorrectly suggested that the existing dense `Transformer` should become
  an input to `OLMoDDPTrainModule`.
- The intended direction is a dedicated DDP model class hierarchy.

### 2026-06-16: Canonical DDP Names, MoE Compatibility Aliases

Decision: make `OLMoDDPModel`, `OLMoDDPTrainModule`, and
`OLMoDDPTrainModuleConfig` the canonical implementation names. Keep
`MoEFusedV2Transformer`, `MoEV2TransformerTrainModule`, and
`MoEV2TransformerTrainModuleConfig` as compatibility aliases.

Rationale:

- The DDP stack should own the implementation relation.
- Existing scripts and configs can keep importing old MoE V2 names during the
  migration.
- This avoids an inheritance hierarchy where DDP appears to be a child of MoE.

### 2026-06-16: Disable Legacy DDP On The FSDP-Oriented Transformer Stack

Decision: selecting `DataParallelType.ddp` through `TransformerTrainModule`
now raises an `OLMoConfigurationError`. Direct calls to `Transformer.apply_ddp()`
also raise the same kind of configuration error.

Rationale:

- The old path used the FSDP-oriented `Transformer` with composable DDP
  `replicate()`.
- Keeping it available would blur the intended split between the FSDP
  `TransformerTrainModule` stack and the OLMo-owned DDP stack.
- Dense DDP work should happen through a dedicated `OLMoDDPModel`-family model
  and `OLMoDDPTrainModule`, not by reviving the legacy generic Transformer DDP
  backend.

### 2026-06-16: Promote Config And Optimizer Names Too

Decision: make `OLMoDDPModelConfig`, `OLMoDDPOptimizerConfig`, and
`OLMoDDPOptimizer` the canonical public names. Keep
`MoEFusedV2TransformerConfig`, `MoEFusedV2OptimizerConfig`, and
`MoEFusedV2Optimizer` as compatibility aliases.

Rationale:

- The DDP stack is still intentionally MoE-centered; MoE is the main workload
  and the optimizer remains built around expert-aware state layout.
- Public names should describe the owning training stack, not make DDP look
  like a child of MoE.
- Alias identity preserves old imports and old serialized `_CLASS_` config
  paths, while new serialization records the promoted DDP names.

### 2026-06-16: DDP File Owns The Train-Module Implementation

Decision: move the full `OLMoDDPTrainModule` implementation into
`transformer/ddp_train_module.py`. Keep `transformer/moe_train_module.py` as a
small compatibility shim that imports `OLMoDDPTrainModule` and aliases
`MoEV2TransformerTrainModule`.

Rationale:

- The implementation file should match the canonical stack ownership.
- The old module path is still valuable for existing scripts and tests that
  import `MoEV2TransformerTrainModule` directly.
- The shim avoids duplicated implementations while keeping old import paths
  working.

### 2026-06-16: DDP Package Owns The Transformer-Block Implementation

Decision: move the transformer-style DDP block implementation into
`olmo_core.nn.ddp.block` and make `OLMoDDPTransformerBlock` plus
`OLMoDDPTransformerBlockConfig` the canonical class names. Keep
`olmo_core.nn.moe.v2.block` as a compatibility shim for
`MoEFusedV2TransformerBlock` and `MoEFusedV2TransformerBlockConfig`.

Rationale:

- The DDP stack should not have its primary block implementation owned by an
  `nn/moe/v2` module path.
- OLMo, Qwen, and GPT-OSS MoE builders can use the DDP-named block config while
  old config `_CLASS_` paths remain loadable.
- The implementation is still MoE-heavy today; this rename establishes the
  ownership boundary before the block grows a dense feed-forward path.
- Nemotron keeps `NemotronBlock` because its residual topology is not the
  two-slot transformer-block topology.

### 2026-06-16: DDP Package Owns The Model Implementation

Decision: move the full `OLMoDDPModel` implementation into
`olmo_core.nn.ddp.model`. Keep `olmo_core.nn.moe.v2.model` as a small
compatibility shim that imports `OLMoDDPModel` and aliases
`MoEFusedV2Transformer`.

Rationale:

- The DDP stack now owns the model, block, train module, config, and optimizer
  names.
- The old MoE V2 module path remains loadable for existing scripts and config
  references.
- This keeps implementation ownership consistent before the model stops
  depending on compatibility with the FSDP-oriented `Transformer` shell.

### 2026-06-16: Dense First Layer In DDP Launch Scripts

Decision: existing launch scripts that use a dense first layer can continue to
use a dense `TransformerBlock` override during the transition. The target DDP
shape is for that first layer to be represented by `OLMoDDPTransformerBlock`
configured as a shared-only block with one shared expert and no routed experts.

Rationale:

- The current launch script pattern, for example
  `src/scripts/train/OLMoE3-dev-260614-s001.py`, uses layer 0 as dense to avoid
  early load-balancing instability.
- Today this works because `OLMoDDPModel` still inherits the old transformer
  construction path and has runtime checks that skip non-MoE blocks.
- Long term, relying on the FSDP-oriented dense `TransformerBlock` inside the
  DDP model is stack mixing. Making `OLMoDDPTransformerBlock` use the
  shared-only dense path is the cleaner follow-up.

### 2026-06-16: Dense DDP Blocks Use Shared Experts

Decision: do not add a separate dense `feed_forward` member to
`OLMoDDPTransformerBlock` for the DDP stack. A DDP-native dense transformer
block is represented as a shared-only block:

```text
routed_experts = None
shared_experts = SharedExpertsConfig(num_experts=1, ...)
shared_experts_router = None
```

In this shape, `is_moe` means "has routed experts", not "has an
expert-shaped MLP".

Rationale:

- The DDP stack is MoE-first, and shared experts are already the replicated
  dense MLP path inside that stack.
- Shared-only dense blocks can reuse existing DDP-stack rowwise FP8, optimizer,
  initialization, and parameter ownership logic.
- Adding `feed_forward` would create a second MLP implementation family inside
  `OLMoDDPTransformerBlock` and make the DDP/FSDP split blurrier.
- Ignoring checkpoint naming compatibility removes the main reason to preserve
  the old dense `FeedForward` module shape.

Consequences:

- Layer-0 dense overrides in active DDP launch scripts should become
  `OLMoDDPTransformerBlockConfig` with one shared expert and no routed experts.
- EP, router metrics, load-balancing checks, and TBO MoE boundaries should key
  off routed experts.
- If future dense DDP variants need more MLP forms, extend the shared-expert
  family rather than adding the FSDP `FeedForward` path to this block.

### 2026-06-18: Keep DDP Init-Sync And Serialize Startup Group Creation

Decision: keep `MultiGroupDistributedDataParallel(init_sync=True)` as the
default for `OLMoDDPModel.apply_dp()`. Add startup diagnostics around DDP
wrapping and init-sync, and serialize explicit startup process-group creation
phases with world barriers:

```text
PP P2P process groups
global barrier
high-priority EP-MP process groups
global barrier
DDP wrapping and init-sync
```

`OLMO_DDP_INIT_SYNC=0` can disable DDP init-sync only as an emergency
debug/bring-up override. `OLMO_DDP_DEBUG_INIT_SYNC=1` logs each
`MultiGroupDistributedDataParallel.init_sync()` process-group verification and
broadcast boundary.

Rationale:

- The DDP startup broadcast/shape check is a useful safety assertion and should
  work correctly.
- A 64-node `OLMoE3-dev-260614-m001` run on 2026-06-18 initially looked like an
  async-bookkeeping hang because rank 0 had printed `Creating new process group
  for async bookkeeping`, while ranks 48-63 were sampled in
  `_verify_param_shape_across_processes()` from
  `MultiGroupDistributedDataParallel.init_sync()`.
- A later live run with `OLMO_DDP_INIT_SYNC=0` still stalled before DDP
  wrapping: rank-0 workers were sampled inside `dist.new_subgroups_by_enumeration`
  for the high-priority EP-MP process group, while node-48 workers were sampled
  inside `dist.new_subgroups_by_enumeration` for PP P2P process groups.
- That points to startup process-group creation phase overlap/order rather than
  DDP init-sync itself as the first thing to fix.

Consequences:

- Keep trainer async bookkeeping enabled. This decision does not disable the
  bookkeeping process group.
- Keep DDP init-sync enabled by default.
- Do not let faster ranks enter a later `new_subgroups_by_enumeration()` phase
  while slower ranks are still creating the previous startup group family.
- If init-sync still stalls after process-group creation is serialized, use
  `OLMO_DDP_DEBUG_INIT_SYNC=1` to identify the exact DDP process group and
  parameter range.

## Progress Log

### 2026-06-16

Completed:

- Created branch `tianhua/ddp-promotion`.
- Added `OLMoDDPModel` as the promoted model entry point.
- Added `OLMoDDPTrainModule` as the promoted train-module entry point.
- Added `OLMoDDPTrainModuleConfig`.
- Added `transformer/ddp_train_module.py` bridge import path.
- Updated core exports and runtime checks to prefer the new train-module name
  while preserving old-name compatibility.
- Added `src/test/nn/moe/v2_ddp_promotion_test.py`.
- Added `olmo_core.nn.ddp` as the DDP-named model import bridge.
- Updated `MoEFusedV2TransformerConfig.build()` to import `OLMoDDPModel` via
  the DDP bridge.
- Extended the promotion test to cover `olmo_core.nn.ddp` and lazy
  `olmo_core.nn` imports.
- Reverted dense `Transformer.apply_dp()`.
- Swapped DDP/MoE implementation relationships so DDP names are canonical and
  MoE names are aliases.
- Disabled the legacy `TransformerTrainModule` DDP backend and the direct
  `Transformer.apply_ddp()` side door.
- Updated the pipeline FLOP test to use FSDP instead of the disabled generic DDP
  path.
- Added regression coverage for both disabled legacy DDP entry points.
- Promoted the remaining config and optimizer surfaces:
  `OLMoDDPModelConfig`, `OLMoDDPOptimizerConfig`, and `OLMoDDPOptimizer`.
- Kept old MoE V2 model-config and optimizer names as aliases.
- Updated Qwen and GPT-OSS MoE config builders to return the DDP-named model
  config.
- Extended promotion tests to cover alias identity and old/new `_CLASS_`
  round-tripping.
- Moved the train-module implementation from `moe_train_module.py` to
  `ddp_train_module.py`.
- Reduced `moe_train_module.py` to a compatibility shim.
- Updated DDP train-module error/NVTX labels to use `OLMoDDPTrainModule`.
- Added test coverage for the old `moe_train_module` import path.
- Added `ddp/olmo_ddp_stack_global_design.md` to record the current global
  shape: `OLMoDDPTrainModule`, `OLMoDDPModel`, `OLMoDDPTransformerBlock`, and
  `NemotronBlock` as the separate hybrid block.
- Moved the transformer-style block implementation to
  `olmo_core.nn.ddp.block`.
- Renamed `MoEFusedV2TransformerBlock` and
  `MoEFusedV2TransformerBlockConfig` to `OLMoDDPTransformerBlock` and
  `OLMoDDPTransformerBlockConfig`.
- Kept the old MoE V2 block names and module path as compatibility aliases.
- Updated Qwen, GPT-OSS, model/runtime casts, and DDP/MoE helper type hints to
  use the canonical block names.
- Added promotion-test coverage for DDP block import surfaces and old/new block
  config `_CLASS_` paths.
- Moved the model implementation to `olmo_core.nn.ddp.model`.
- Reduced `olmo_core.nn.moe.v2.model` to a compatibility shim.
- Updated `olmo_core.nn.ddp` to export `OLMoDDPModel` from the canonical model
  module.
- Added promotion-test coverage for the canonical model module path.
- Updated the rowwise TBO test to import the model from the DDP module path.
- Made shared-only `OLMoDDPTransformerBlock` the DDP-native dense block shape.
- Changed `OLMoDDPTransformerBlock.is_moe` to mean "has routed experts".
- Implemented `combined_forward_shared_only()`.
- Updated `OLMoDDPModel` FP8 cache/anchor hooks to operate on all DDP blocks,
  including shared-only blocks.
- Removed the `TransformerBlock` initialization fallback from `OLMoDDPModel`;
  non-DDP blocks now raise a configuration error.
- Updated `src/scripts/train/OLMoE3-dev-260614-s001.py` layer-0 override to use
  `OLMoDDPTransformerBlockConfig` with `SharedExpertsConfig(num_experts=1)`.
- Restored old `olmo_core.nn.moe.v2.block` re-exports for shared/routed expert
  and router configs used by older launch scripts.
- Added `src/test/nn/moe/v2_shared_only_ddp_block_test.py`.
- Added `OLMoDDPModel` topology iterators:
  `named_ddp_blocks`, `named_routed_blocks`, `named_shared_blocks`,
  `named_ep_no_sync_blocks`, and `named_fp8_blocks`, with unnamed convenience
  variants.
- Replaced model-level metrics, EP setup, FP8 cache/anchor hooks, no-sync
  counts, event purge/install, and post-batch loops with those topology views.
- Added test coverage showing shared-only layer 0 is a DDP/shared block while
  layer 1 is the routed/EP no-sync block.

Verification:

```text
python -m compileall -q <touched files>
pytest -q src/test/nn/moe/v2_ddp_promotion_test.py
pytest -q src/test/nn/transformer/model_test.py::test_transformer_apply_ddp_is_disabled src/test/train/train_module/transformer/config_test.py::test_transformer_train_module_rejects_legacy_ddp src/test/train/train_module/transformer/config_test.py::test_pp_num_flops_per_token src/test/nn/moe/v2_ddp_promotion_test.py
pytest -q src/test/nn/moe/v2_ddp_promotion_test.py src/test/nn/moe/v2_tbo_test.py src/test/train/train_module/transformer/config_test.py::test_transformer_train_module_rejects_legacy_ddp
pytest -q src/test/nn/moe/v2_ddp_promotion_test.py src/test/train/train_module/transformer/config_test.py::test_transformer_train_module_rejects_legacy_ddp
pytest -q src/test/nn/moe/v2_context_parallel_test.py::test_moe_v2_cp_dp_mesh_groups_cpu
pytest -q src/test/nn/moe/v2_ddp_promotion_test.py src/test/nn/moe/v2/ep_no_sync_tbo_rowwise_test.py
pytest -q src/test/nn/moe/v2_context_parallel_test.py::test_moe_v2_cp_dp_mesh_groups_cpu src/test/nn/moe/v2_context_parallel_test.py::test_moe_v2_block_apply_cp_cpu
OLMO_USE_OWN_SYMM_MEM=0 pytest -q src/test/nn/moe/v2_block_no_sync_test.py::test_v2_ep_no_sync_hard_fail_setup
OLMO_USE_OWN_SYMM_MEM=0 pytest -q src/test/nn/moe/v2_tbo_test.py
python - <<'PY'
from olmo_core.nn.ddp import OLMoDDPModel
from olmo_core.nn.ddp.model import OLMoDDPModel as Direct
from olmo_core.nn.moe.v2.model import MoEFusedV2Transformer, OLMoDDPModel as Old
assert OLMoDDPModel is Direct is Old is MoEFusedV2Transformer
print(OLMoDDPModel.__module__)
PY
pytest -q src/test/nn/moe/v2_ddp_promotion_test.py
pytest -q src/test/nn/moe/v2/ep_no_sync_tbo_rowwise_test.py
pytest -q src/test/nn/moe/v2_shared_only_ddp_block_test.py src/test/nn/moe/v2_ddp_promotion_test.py
pytest -q src/test/nn/moe/v2_context_parallel_test.py::test_moe_v2_cp_dp_mesh_groups_cpu src/test/nn/moe/v2_context_parallel_test.py::test_moe_v2_block_apply_cp_cpu
OLMO_USE_OWN_SYMM_MEM=0 pytest -q src/test/nn/moe/v2_tbo_test.py
python -m compileall -q src/olmo_core/nn/ddp/model.py src/test/nn/moe/v2_shared_only_ddp_block_test.py
pytest -q src/test/nn/moe/v2_shared_only_ddp_block_test.py src/test/nn/moe/v2_ddp_promotion_test.py
pytest -q src/test/nn/moe/v2_context_parallel_test.py::test_moe_v2_cp_dp_mesh_groups_cpu src/test/nn/moe/v2_context_parallel_test.py::test_moe_v2_block_apply_cp_cpu
python - <<'PY'
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from olmo_core.nn.ddp.block import OLMoDDPTransformerBlockConfig

path = Path('src/scripts/train/OLMoE3-dev-260614-s001.py')
spec = importlib.util.spec_from_file_location('olmoe3_dev_260614_s001', path)
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
old_argv = sys.argv[:]
sys.argv = [str(path), 'noop']
try:
    spec.loader.exec_module(mod)
finally:
    sys.argv = old_argv

class Tokenizer:
    def padded_vocab_size(self):
        return 1024

cfg = mod.build_model_config(SimpleNamespace(tokenizer=Tokenizer()))
block0 = cfg.block_overrides[0]
assert isinstance(block0, OLMoDDPTransformerBlockConfig)
assert block0.routed_experts is None
assert block0.routed_experts_router is None
assert block0.shared_experts is not None
assert block0.shared_experts.num_experts == 1
print(type(block0).__name__, block0.shared_experts.hidden_size)
PY
git diff --check
```

Result: targeted promotion, TBO, rowwise TBO, and CPU context-parallel checks
passed. Pytest emitted CUDA environment warnings unrelated to the patch.

Follow-up correction:

- `src/test/nn/moe/v2/restore_unpermute_fused_test.py` originally failed
  because `olmo_core.nn.moe.utils` imported `transformer_engine_torch` before
  importing top-level `transformer_engine`. In this wheel layout the top-level
  package initializes the loader for the `wheel_lib` extension. Import order was
  fixed and the full restore-unpermute fused suite now passes.
- The rowwise symmetric-memory registration failure was a test ordering issue:
  rowwise mode was toggled after `apply_ep()`, but `apply_ep()` is where the
  OLMo symmetric-memory group is registered. The rowwise test helper now sets
  `ExpertParallelConfig(path="rowwise_nvshmem")` before `apply_ep()`.

Launch script DDP wiring update:

- Updated `src/scripts/train/OLMoE3-dev-260614-s001.py` to use the promoted
  public DDP names:
  `OLMoDDPModelConfig`, `OLMoDDPTrainModuleConfig`, and
  `OLMoDDPOptimizerConfig`.
- Switched the script's shared/routed expert and router config imports away
  from the old `olmo_core.nn.moe.v2.block` compatibility module.
- Kept the layer-0 dense workaround in the agreed DDP-native shape:
  `OLMoDDPTransformerBlockConfig` with no routed experts and one shared expert.
- Made the script importable without requiring `sys.argv[1]`, so config probes
  and tooling can load it without faking a launch command.

Verification:

```text
python -m compileall -q src/scripts/train/OLMoE3-dev-260614-s001.py
python - <<'PY'
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from olmo_core.nn.ddp.block import OLMoDDPTransformerBlockConfig
from olmo_core.nn.transformer import OLMoDDPModelConfig
from olmo_core.optim import OLMoDDPOptimizerConfig
from olmo_core.train.train_module import OLMoDDPTrainModuleConfig

path = Path('src/scripts/train/OLMoE3-dev-260614-s001.py')
spec = importlib.util.spec_from_file_location('olmoe3_dev_260614_s001', path)
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)

class Tokenizer:
    def padded_vocab_size(self):
        return 1024

common = SimpleNamespace(tokenizer=Tokenizer(), max_sequence_length=mod.SEQUENCE_LENGTH)
model_cfg = mod.build_model_config(common)
assert isinstance(model_cfg, OLMoDDPModelConfig)
assert isinstance(model_cfg.block, OLMoDDPTransformerBlockConfig)
block0 = model_cfg.block_overrides[0]
assert isinstance(block0, OLMoDDPTransformerBlockConfig)
assert block0.routed_experts is None
assert block0.routed_experts_router is None
assert block0.shared_experts is not None
assert block0.shared_experts.num_experts == 1
train_cfg = mod.build_train_module_config(common)
assert isinstance(train_cfg, OLMoDDPTrainModuleConfig)
assert isinstance(train_cfg.optim, OLMoDDPOptimizerConfig)
print(type(model_cfg).__name__, type(block0).__name__, type(train_cfg).__name__, type(train_cfg.optim).__name__)
PY
git diff --check
```

June 12 model-family script update:

- Updated the Qwen 3 / Qwen 3.5-3.6 train recipe
  `src/scripts/train/Qwen3-moe-dev-260612.py` to use
  `OLMoDDPTrainModuleConfig` and `OLMoDDPOptimizerConfig`.
- `src/scripts/train/Qwen3-30B-A3B-dev-260614.py` remains a thin wrapper around
  the shared Qwen recipe and inherits that fix.
- Updated `src/scripts/train/GPT-OSS-20B-dev-260614.py` to use
  `OLMoDDPTrainModuleConfig` and `OLMoDDPOptimizerConfig`.
- Qwen and GPT-OSS conversion scripts needed no code changes: their builders
  already return `OLMoDDPModelConfig` and use `OLMoDDPTransformerBlockConfig`.
- Nemotron conversion still round-trips as generic `TransformerConfig` because
  the hybrid `NemotronBlock` layout is not yet an `OLMoDDPTransformerBlock`
  topology.
- Updated `src/scripts/train/Nemotron3-nano-moe-dev-260613.py` so it no longer
  defaults into the disabled legacy Transformer DDP backend. The script now
  defaults to `NEMOTRON_DATA_PARALLEL=none`, accepts `fsdp`/`hsdp` for the
  generic Transformer stack, and raises a clear error for `ddp` until Nemotron
  has a DDP-native block/topology adapter.
- Fixed a generic `TransformerTrainModule` `dp_config=None` guard exposed by the
  Nemotron single-rank smoke under `torchrun --nproc-per-node=1`.

Verification:

```text
python -m compileall -q \
  src/scripts/train/Qwen3-moe-dev-260612.py \
  src/scripts/train/Qwen3-30B-A3B-dev-260614.py \
  src/scripts/train/GPT-OSS-20B-dev-260614.py \
  src/scripts/train/Nemotron3-nano-moe-dev-260613.py \
  src/scripts/convert_qwen3_moe_hf_to_olmo.py \
  src/scripts/convert_qwen3_30b_a3b_hf_to_olmo.py \
  src/scripts/convert_gpt_oss_20b_hf_to_olmo.py \
  src/scripts/convert_nemotron3_nano_hf_to_olmo.py

python - <<'PY'
# Config probe: Qwen/GPT builders produce OLMoDDPModelConfig and their recipes
# produce OLMoDDPTrainModuleConfig + OLMoDDPOptimizerConfig.
PY

HF_HUB_DISABLE_PROGRESS_BARS=1 python scripts/convert_qwen3_30b_a3b_hf_to_olmo.py \
  --output-path /tmp/qwen3-30b-ddp-refactor-dry \
  --attention-backend torch \
  --max-layers 1 \
  --dry-run
HF_HUB_DISABLE_PROGRESS_BARS=1 python scripts/convert_qwen3_moe_hf_to_olmo.py \
  --hf-model Qwen/Qwen3.6-35B-A3B \
  --output-path /tmp/qwen36-ddp-refactor-dry \
  --attention-backend torch \
  --max-layers 1 \
  --dry-run
HF_HUB_DISABLE_PROGRESS_BARS=1 python scripts/convert_gpt_oss_20b_hf_to_olmo.py \
  --output-path /tmp/gpt-oss-ddp-refactor-dry \
  --attention-backend torch \
  --max-layers 1 \
  --dry-run
HF_HUB_DISABLE_PROGRESS_BARS=1 python scripts/convert_nemotron3_nano_hf_to_olmo.py \
  --output-path /tmp/nemotron-ddp-refactor-dry \
  --attention-backend torch \
  --dry-run

QWEN_* tiny debug dry_run succeeded.
GPT_OSS_* tiny debug dry_run succeeded.
NEMOTRON_* tiny debug dry_run succeeded with NEMOTRON_DATA_PARALLEL=none.

CUDA_VISIBLE_DEVICES=0 ... torchrun --standalone --nproc-per-node=1 \
  scripts/train/Qwen3-moe-dev-260612.py train qwen-ddp-refactor-step2 ai2/jupiter \
  --trainer.callbacks.checkpointer.enabled=false \
  --trainer.callbacks.wandb.enabled=false \
  --trainer.metrics_collect_interval=1

CUDA_VISIBLE_DEVICES=0 ... torchrun --standalone --nproc-per-node=1 \
  scripts/train/GPT-OSS-20B-dev-260614.py train gpt-oss-ddp-refactor-step ai2/jupiter \
  --trainer.callbacks.checkpointer.enabled=false \
  --trainer.callbacks.wandb.enabled=false \
  --trainer.metrics_collect_interval=1

CUDA_VISIBLE_DEVICES=0 ... NEMOTRON_DATA_PARALLEL=none \
  torchrun --standalone --nproc-per-node=1 \
  scripts/train/Nemotron3-nano-moe-dev-260613.py train nemotron-refactor-step2 ai2/jupiter \
  --trainer.callbacks.checkpointer.enabled=false \
  --trainer.callbacks.wandb.enabled=false \
  --trainer.metrics_collect_interval=1

git diff --check
```

Result:

- Qwen one-step DDP smoke passed with `train/CE loss=11.55`,
  `optim/step skipped=0.0`.
- GPT-OSS one-step DDP smoke passed with `train/CE loss=11.57`,
  `optim/step skipped=0.0`.
- Nemotron one-step single-rank generic smoke passed with `train/CE loss=11.55`.

## June 16 Full Converted Checkpoint Load Smokes

Goal: delete stale converted checkpoint roots, regenerate full converted
checkpoints with the current conversion scripts, then load them through the
current training recipes on tokenizer-matched pretraining shards.

Converted checkpoint roots regenerated:

- `/workspace/checkpoint/qwen3-30b-a3b-olmo`
- `/workspace/checkpoint/qwen3.6-35b-a3b-olmo`
- `/workspace/checkpoint/gpt-oss-20b-olmo`
- `/workspace/checkpoint/nemotron3-nano-30b-a3b-olmo`

Data shards:

- Reused existing Qwen3-30B and GPT-OSS retokenized Dolma shard files under
  `/workspace/tasks/june12/scratch`.
- Created matching Qwen3.6 and Nemotron retokenized shards from the same source
  Dolma shard, using `Qwen/Qwen3.6-35B-A3B` and
  `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` tokenizers.

Results:

- Qwen3-30B DDP load smoke passed on 8 GPUs:
  `train/CE loss=2.157`, `train/PPL=8.644`, `optim/step skipped=0.0`.
- GPT-OSS DDP synced-EP path loaded but stalled in dry-run after a zero-token
  all-to-all warning. The rowwise no-sync path passed on 8 GPUs with no token
  drops, but loss was high for the target calibration band:
  `train/CE loss=4.701`, `train/PPL=110.0`, `optim/step skipped=0.0`.
  This is a GPT-specific follow-up: the checkpoint loads and trains, but the
  loaded-model quality on this shard is not yet the expected low-loss signal.
- Qwen3.6 DDP load smoke passed on 8 GPUs, including GatedDeltaNet blocks:
  `train/CE loss=2.713`, `train/PPL=15.08`, `optim/step skipped=0.0`.
- Nemotron remains on the generic Transformer/FSDP stack, not the DDP-native
  stack. Its FSDP load smoke passed on 8 GPUs after fixing Mamba `A_log`
  initialization for DTensor parameters:
  `train/CE loss=2.798`, `train/PPL=16.41`.

Implementation note:

- `NemotronMamba2Mixer.reset_parameters()` now copies the deterministic
  `A_log` initialization through `distribute_tensor()` when FSDP has already
  converted the parameter to a DTensor. Without that, the generic FSDP path
  failed before checkpoint load with mixed `Tensor`/`DTensor` copy operands.

## June 16 Launch Script Mode Split

Decision: keep two explicit script families for model-family smoke runs.

- `*-converted-260616.py` scripts load converted OLMo-format checkpoints, use
  the model-family tokenizer, and default to the matching retokenized sample
  shard. Their vocab size is the converted checkpoint/model tokenizer vocab.
- `*-random-dolma-260616.py` scripts force random init, clear checkpoint/data
  path env vars for the family, use `TokenizerConfig.dolma2()`, and fall back to
  the Dolma data mix. Their vocab size is the Dolma tokenizer vocab.

Implementation note:

- The shared Qwen/GPT-OSS/Nemotron implementation scripts now default to the
  Dolma tokenizer and only use local numpy paths when `*_DATA_PATHS` or
  `*_DEFAULT_DATA_PATH` is provided.
- Torch-backend dry-runs should not fail just because Transformer Engine is
  installed but its native library cannot be loaded. The TE attention shim now
  treats `OSError` during `transformer_engine.pytorch` import like an unavailable
  optional dependency and preserves the original exception if TE attention is
  explicitly requested.

Verification:

- `python -m py_compile` over the modified attention shim and all new/updated
  model-family launch scripts.
- `dry_run` passed for Qwen3-30B, Qwen3.6, GPT-OSS, and Nemotron random-Dolma
  wrappers.
- `dry_run` passed for Qwen3-30B, Qwen3.6, GPT-OSS, and Nemotron converted
  wrappers.

## June 18 Skip-Step NaN / Grad-Spike Handling

Observation: `OLMoE3-dev-260614-m002.py` reached the first NaN loss at step
4436 after normal rank-0 metrics at step 4430
(`train/CE loss=2.329`, `optim/total grad norm=0.1618`,
`optim/step skipped=0.0`). By the step-4440 metrics the run was permanently
NaN with `optim/step skipped=1.0000`, all rowwise token drop rates at `0.8438`,
and all rowwise symmetric-buffer utils at `1.0000`.

Decision / fix direction:

- Nonfinite loss or total grad norm in the DDP optimizer should hard-fail before
  the update. Do not treat NaN as a recoverable skip-step event.
- The check must not introduce a host sync on the normal path. Use
  `torch._assert_async(torch.isfinite(...).all(), ...)` in
  `OLMoDDPOptimizer.step()`.
- Keep the AdamW foreach hot path free of extra skip-mask scaling. In the DDP
  optimizer, nonfinite loss/grad norm now hard-fails and finite outliers are
  clipped before AdamW moment math, so the generic `step_factor` arithmetic mask
  remains sufficient without adding another per-parameter foreach allocation.

Notes:

- A skipped step with nonfinite loss/grad norm should now fail before optimizer
  state or parameters are updated.
- The bug is not PP-specific, but PP can make it easier to hit if accumulated
  grads are spikier. Continue investigating PP-specific sources of the first
  spike separately.
- `OLMoDDPOptimizerConfig.check_nan_inf_grad` now exists and defaults to `True`.
- `OLMO_DDP_DEBUG_GRAD_NORMS=<N>` prints the top `N` local grad norms on
  selected ranks, and `OLMO_DDP_DEBUG_GRAD_NORMS_MIN=<threshold>` can gate that
  debug logging until the total grad norm crosses a threshold. This is a
  sync-heavy diagnostic path and should stay off in normal training.

## June 18 Rowwise Capacity Padding / Grad Spike Finding

Observation: the BF16 rowwise no-sync path used capacity-padded local expert
split sizes for `routed_experts`, while the FP8 path used true local expert
split sizes. This conflicted with the rowwise combine-backward contract:
`rowwise_dispatch_put` writes only valid route rows, and the reused symmetric
grad buffer can contain stale data in untouched capacity rows.

Decision:

- Rowwise dispatch/combine buffers remain capacity-sized.
- Valid routed rows are laid out densely at the front of the rank-major expert
  buffer. Capacity padding is tail-only.
- Grouped expert GEMMs and their backward/wgrad must use true
  `recv_splits_by_src_local.sum(dim=0)` expert counts, not capacity-padded
  counts.
- Tail rows may be uninitialized/stale and must stay outside grouped-mm offsets.
  They are safe only because rowwise combine kernels address explicit valid
  route rows.

Implementation note: the normal BF16 rowwise path and low-priority rowwise TBO
path now pass true local expert counts into `routed_experts`. This avoids padded
tail rows participating in expert backward/wgrad, which is a plausible source
of rare pre-NaN grad spikes without an obvious forward-loss anomaly.

## Open Work

### Short Term

- Move remaining train-module internals, messages, and casts from MoE names to
  DDP names where that does not obscure MoE-specific behavior.
- Continue reducing `OLMoDDPModel`'s dependency on the FSDP-oriented
  `Transformer` implementation where the shared construction path stops being
  clean.
- Decide how a future no-EP/dense DDP mode should use the now-canonical
  `OLMoDDPOptimizer` without weakening the expert-aware optimizer path.

### Medium Term

- Extract the private MoE V2 mesh/process-group construction into a shared DDP
  topology object.
- Teach the train module to consume explicit parameter families:
  `dense`, `expert`, and future FP8 logical expert stores.
- Separate MoE-only post-batch, FP8 cache, and metric hooks only where they
  block non-MoE DDP-stack models.
- Clarify direct checkpoint behavior for dense/no-EP DDP training.

## Related Notes

- `dev_notes/ddp/multigroup_ddp_backend.md`
- `dev_notes/moe/train_module_orchestration.md`
- `dev_notes/moe/ddp_model_topology_and_slots_design.md`
- `dev_notes/optimizer/moe_fused_v2_optimizer_state_layout.md`
