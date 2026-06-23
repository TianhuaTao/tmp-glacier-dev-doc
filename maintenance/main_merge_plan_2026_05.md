# Merge Main Into MoE Branch Plan

Date: 2026-05-18

Status: Merge branch committed for review

## Purpose

Plan and track the merge of current main into the long-lived MoE development
branch.

The goal is not just to clear conflicts. The merged branch should keep the MoE
V2 runtime intact while adopting main's newer infrastructure. This branch is
expected to become the future default/mainline direction because most future
training will be MoE-heavy.

## Baseline

Working branch:

```text
/workspace/OLMo-core
source branch: tianhua/olmoe-dev-v2
source HEAD:   86a92e39b prepare for merge main
merge branch:  merge/main-into-olmoe-v2-2026-05-18
merge commit:  9f1ac1891 Merge origin/main into MoE V2 branch
```

Reference main:

```text
/workspace/ref/OLMo-core
branch: main
HEAD:   1af17a441 Fix PP FLOPs: capture full model before pipeline split (#680)
```

The `/workspace/OLMo-core` clone already has `origin/main` at `1af17a441`, so
the reference repo and the local remote-tracking main agree.

Merge base:

```text
53dced5e3 Internal olmo3 32b midtrain/long context scripts (#450)
```

Change volume from the merge base:

```text
main side:   136 commits, 293 files changed
branch side: 271 commits, 469 files changed
overlap:      51 files changed on both sides
dry merge:    30 content conflicts
```

## Merge Stance

Use a merge commit, not a rebase. The branch already has previous main merges
and a large MoE-specific history, so rewriting the branch would make conflict
review harder and would not materially improve the eventual upstream PR.

Resolution principle:

- Prefer main for generic framework APIs, tests, callbacks, data/eval
  infrastructure, and public non-MoE behavior when it does not conflict with
  MoE V2 requirements.
- Preserve branch behavior for MoE V2 runtime, NVSHMEM/symmetric-memory paths,
  custom EP/PP plumbing, MoE optimizer/checkpoint semantics, and the container
  versions needed by those paths.
- When both sides independently added the same concept, keep the main API shape
  and port branch-specific semantic changes into that shape.
- Keep main's existing FSDP-based/legacy MoE code path alive. MoE V2 should
  stand side by side for now and eventually replace legacy paths deliberately,
  not accidentally during this merge.

## Decisions From Review

- MoE dependencies win. Torch 2.11 is required. Adopt main dependencies only
  when they do not conflict with the MoE runtime, custom kernels, TE 2.14, FA4
  4.0.0b12, or the branch's container assumptions.
- Keep MoE's train-module config separate in the first pass. Reusing the base
  config plus MoE-only options caused problems before; we can factor common
  pieces later after the merged code is stable.
- MoE should adopt main's `sequence_mixer` direction. This is one of the main
  reasons to merge: future MoE blocks should be able to use GDN and other
  sequence mixers.
- Context parallelism is not supported in MoE V2 right now. The merge should
  not silently enable CP for MoE just because main's dense transformer path has
  new CP style objects.
- MoE FLOP accounting should continue to use the global config, not live module
  parameter counting. Module-level FLOP counting becomes inaccurate after
  sharding; the config stays closer to the intended global model.
- LR schedules should converge into a common scheduler area shared by both dense
  and MoE training.
- Optimizer paths should remain separate. Main mostly treats optimizers as
  algorithms under FSDP; MoE V2's optimizer is tied to DDP, expert placement,
  gradient layout, checkpoint state layout, and the training workflow.
- Trainer, callbacks, checkpointing, low-risk overlaps, and tests look broadly
  acceptable as planned; resolve them by preserving main lifecycle improvements
  and MoE-specific hooks.

## Proposed Command Shape

Do this only after reviewing this note:

```bash
cd /workspace/OLMo-core
git status --short --branch
git rev-parse --short HEAD origin/main
git switch -c merge/main-into-olmoe-v2-2026-05-18
git rerere enable
git merge --no-ff origin/main
```

During conflict resolution, keep `/workspace/ref/OLMo-core` open as the clean
main reference and use the merge base for three-way comparisons:

```bash
base=$(git merge-base HEAD origin/main)
git diff "$base"..origin/main -- path/to/file
git diff "$base"..HEAD -- path/to/file
```

## Conflict Files From Dry Merge

The dry merge was produced with:

```bash
git merge-tree --write-tree --name-only --messages HEAD origin/main
```

Expected content conflicts:

```text
Makefile
pyproject.toml
src/Dockerfile
src/olmo_core/data/mixes/__init__.py
src/olmo_core/distributed/checkpoint/filesystem.py
src/olmo_core/internal/common.py
src/olmo_core/internal/experiment.py
src/olmo_core/nn/attention/__init__.py
src/olmo_core/nn/attention/backend.py
src/olmo_core/nn/attention/flash_attn_api.py
src/olmo_core/nn/transformer/block.py
src/olmo_core/nn/transformer/config.py
src/olmo_core/nn/transformer/init.py
src/olmo_core/nn/transformer/model.py
src/olmo_core/optim/__init__.py
src/olmo_core/optim/adamw.py
src/olmo_core/optim/scheduler.py
src/olmo_core/train/callbacks/console_logger.py
src/olmo_core/train/callbacks/evaluator_callback.py
src/olmo_core/train/callbacks/speed_monitor.py
src/olmo_core/train/callbacks/wandb.py
src/olmo_core/train/checkpoint.py
src/olmo_core/train/config.py
src/olmo_core/train/train_module/transformer/config.py
src/olmo_core/train/train_module/transformer/pipeline_train_module.py
src/olmo_core/train/trainer.py
src/olmo_core/utils.py
src/test/nn/attention/attention_test.py
src/test/optim/scheduler_test.py
src/test/train/train_module/transformer/config_test.py
```

## Resolution Order

1. Resolve build and dependency files first.

   Files: `Makefile`, `pyproject.toml`, `src/Dockerfile`.

   Main moves the project toward torch 2.10, `dataclass-extensions`,
   registered optim/scheduler config, FA4 from PyPI, `torchao==0.15.0`,
   `ai2-olmo-eval==0.9.0`, Beaker v2/Gantry, and optional FLA/Quack
   dependencies. The MoE branch moves the container to Ubuntu 24.04, torch
   2.11, TE 2.14, FA4 4.0.0b12, newer MOFED, Nsight/beaker/dev tools, and
   disables CUTLASS grouped GEMM for its current path.

   Plan: keep main's package structure and new extras where possible, but
   preserve the branch's torch 2.11 / TE 2.14 / FA4 4.0.0b12 / container
   choices. Main dependency updates are adopted only when they do not conflict
   with MoE. The final container must import torch, TE, flash-attn 3/4, grouped
   GEMM, and the branch's CUDA/NVSHMEM extensions.

2. Resolve config and registration plumbing.

   Files: `src/olmo_core/train/config.py`,
   `src/olmo_core/train/train_module/transformer/config.py`,
   `src/olmo_core/internal/common.py`, `src/olmo_core/internal/experiment.py`.

   Main introduced the upstream `TrainModuleConfig` base, broader config
   registry behavior, lazy/final eval options, and Ulysses/ring context
   parallel style objects. The branch adds `MoEV2TransformerTrainModuleConfig`,
   custom PP stage options, extra DDP settings, `eval_only`, checkpoint-list
   eval, and MoE optimizer wiring.

   Plan: keep a separate MoE train-module config for this merge. Use main's
   dense config shape where useful, but do not force MoE through the shared base
   plus MoE-only option pattern in the first pass. Confirm all config
   serialization/deserialization still handles older MoE YAMLs.

3. Resolve transformer and attention APIs.

   Files: `src/olmo_core/nn/attention/*`,
   `src/olmo_core/nn/transformer/*`.

   Main refactors attention into `SequenceMixerConfig`, adds recurrent/GDN/Qwen3
   /Gemma/block-pattern support, bottom-up FLOP accounting, FA4 generation
   support, and new CP style signatures. The branch splits attention/feed-forward
   norms, adds embedding norm/scale work, and carries MoE/EP/PP-specific forward
   behavior and overlap logic.

   Plan: keep main's generic `sequence_mixer` API and block-pattern support,
   then reapply the branch's split-norm and MoE behavior within that API. MoE
   V2 should accept sequence mixers, but CP remains unsupported for MoE V2 until
   explicitly implemented. FLOP accounting for MoE should use global config
   logic, not post-sharding module parameter counts.

4. Resolve optimizer and scheduler.

   Files: `src/olmo_core/optim/__init__.py`,
   `src/olmo_core/optim/adamw.py`, `src/olmo_core/optim/scheduler.py`.

   Main adds registered optimizer/scheduler configs, Muon/Dion, PowerLR,
   ComposableScheduler, and scheduler tests. The branch independently added
   PowerLR/ComposableScheduler work, modified cosine-with-linear-decay behavior,
   added exact Muon history, and has MoE fused optimizer state handling.

   Plan: converge LR schedules into the shared scheduler area and audit branch
   semantic changes before dropping them. Keep MoE optimizer imports, workflow
   coupling, and state layout separate from generic/FSDP-oriented optimizers.

5. Resolve trainer, callbacks, and checkpointing.

   Files: `src/olmo_core/train/trainer.py`, `src/olmo_core/train/checkpoint.py`,
   `src/olmo_core/distributed/checkpoint/filesystem.py`,
   `src/olmo_core/train/callbacks/*`.

   Main adds checkpoint save/load duration metrics, ephemeral checkpoint
   metadata, async bookkeeping joins, final eval behavior, callback
   `pre_log_metrics()`, HF conversion, model merging, metric saving, and GPU
   metric prefix changes. The branch adds direct MoE state-dict save/load hooks,
   checkpoint compatibility helpers, upcycling/compatibility checkpointers,
   offline checkpoint eval, activation/drop-rate logging, and MoE-specific
   checkpoint memory fixes.

   Plan: keep main's callback/trainer lifecycle and metrics surface, then hang
   MoE direct-save/direct-load behavior off explicit train-module hooks. Avoid
   bypassing main's checkpoint timing metrics, metadata writes, and bookkeeping
   drains.

6. Resolve low-risk overlap and tests.

   Files: `src/olmo_core/data/mixes/__init__.py`, `src/olmo_core/utils.py`,
   affected tests.

   Plan: accept main data/eval additions unless they conflict with branch MoE
   scripts, then update tests to exercise the merged API rather than only
   clearing import failures.

## Akshita Branch Comparison

Reviewed branch:

```text
branch:      origin/akshitab/olmoe-dev-v2
HEAD:        339e352c7 Merge branch 'main' into akshitab/olmoe-dev-v2
old base:    origin/olmoe-dev-v2 @ 83a1cd087 update unit tests to match new structure
main base:   origin/main @ 1af17a441 Fix PP FLOPs: capture full model before pipeline split (#680)
```

This means Akshita's branch is an old MoE V2 snapshot plus current main. It is
not based on the newer Tianhua MoE branch that has continued to add FP8 and the
newer EP/PP/runtime work. The useful diff is therefore the small stack of MoE
compatibility commits after `origin/olmoe-dev-v2`; the large file count is mostly
main merging and formatting.

First-parent commits from the old snapshot:

```text
cedb33122 isort, black
1e40287c3 mypy
831c42104 ruff and mypy
12cec4ab1 remaining ruff errors
2d2ae5a8b fix remaining ruff and mypy errors
5e1958e18 Merge branch 'main' into akshitab/olmoe-dev-v2
d22f7a46c sequence_mixer updates
0b14c9a3a fix ComposableScheduler _post_init_ args
8c9aed3d2 remove duplicated TrainModuleConfig
e31141866 beaker launchable script
63fdb2689 use lazy imports
0677f64e4 fix circular import issue
c2282ae21 fix circular import issue
7e293de4a use MoE specific ExperimentConfig
c05879ad7 sequence_mixer in tests
9bec433d9 fix attn norm
f40ab0be6 add missing global_num_flops_in_batch implementation
2367004a8 train_module.model should work where relevant
8b0a0ac60 temporarily reduce mbz
7181874bb lower mbz
db992f6c4 add missing num_flops_per_token function
bfc9db19b attention -> sequence_mixer in unit test
17de192a0 safe imports
00e2b7b84 Merge branch 'main' into akshitab/olmoe-dev-v2
fa2fb14b7 fix checkpointing
8ef3af5c3 add eval_only mode
9d5cd8dab Merge branch 'main' into akshitab/olmoe-dev-v2
a217107b6 Restore init_feed_forward call for dense blocks
5e1df63dd Fix PP FLOPs in MoEV2TransformerTrainModule: capture full model before split
339e352c7 Merge branch 'main' into akshitab/olmoe-dev-v2
```

Assessment:

- Mostly lint/formatting: the first five commits. Do not wholesale apply them to
  the newer MoE branch; they were made against an older snapshot and would add
  noise/conflict risk.
- Already covered by this merge branch: `sequence_mixer` support in MoE V2,
  scheduler `monkey_patch_decay` compatibility, duplicate `TrainModuleConfig`
  removal, MoE-specific `ExperimentConfig`, attention-norm parameter counting,
  dense/legacy MoE feed-forward initialization, MoE config-side FLOP accounting,
  and `global_num_flops_in_batch`.
- Old launch-script-only work: `e31141866`, `63fdb2689`, `8b0a0ac60`,
  `7181874bb`. These target `OLMoE3-dev-260401-launchable.py`; do not port by
  default because the current branch has newer scripts and runtime assumptions.
- Useful hardening to absorb selectively: safe optional-kernel imports, circular
  import guards in old optimizer paths, explicit async-save rejection for MoE
  direct checkpointing, `train_module.model` convenience where the model is
  unsplit, and config-backed FLOP accounting for MoE V2.
- Deferred: Akshita's generic `--eval-checkpoints` / dense `eval_only` CLI flow.
  MoE V2 already has an `eval_only` path in the newer branch, but the generic
  CLI patch also changes dense and PP optimizer lifecycle. Keep it as a follow-up
  after the main merge branch is stable.

Selective changes applied on the current merge branch:

```text
src/olmo_core/train/checkpoint.py
  - Reject save_async for train modules with direct-save checkpoint hooks.
    MoE V2 should be configured with save_async=False.

src/olmo_core/train/train_module/transformer/moe_train_module.py
  - Use model.config.num_flops_per_token as the source of truth for FLOP
    accounting; fail if the global MoE V2 config is not attached.
  - Add train_module.model accessor only for the non-PP case.

src/olmo_core/train/train_module/transformer/pipeline_train_module.py
  - Add an explicit train_module.model error so pipeline callers do not
    accidentally consume a partial stage as a full model.

src/olmo_core/nn/functional/cross_entropy_loss.py
src/olmo_core/nn/moe/parallel_mlp.py
src/olmo_core/nn/moe/utils.py
src/olmo_core/nn/moe/v2/model.py
src/olmo_core/nn/moe/v2/routed_experts.py
  - Guard optional fused-kernel imports so package imports fail less eagerly.

src/olmo_core/optim/moe_optimizer_old.py
src/olmo_core/optim/zero_optim.py
  - Move TrainModule imports behind TYPE_CHECKING to avoid circular imports.

src/test/nn/moe/v2_block_no_sync_test.py
src/test/nn/moe/v2_tbo_test.py
src/test/nn/moe/v2/restore_unpermute_fused_test.py
  - Use sequence_mixer= in MoE V2 test configs.
```

Verification after selective absorption:

```text
PYTHONPATH=/workspace/OLMo-core/src python -m py_compile <touched files>
PYTHONPATH=/workspace/OLMo-core/src python - <<'PY' ... key MoE/checkpoint imports ... PY
PYTHONPATH=/workspace/OLMo-core/src python -m pytest --collect-only -q \
  src/test/nn/moe/v2_block_no_sync_test.py \
  src/test/nn/moe/v2_tbo_test.py \
  src/test/nn/moe/v2/restore_unpermute_fused_test.py
PYTHONPATH=/workspace/OLMo-core/src python -m pytest src/test/optim/scheduler_test.py -q
```

Results: compile OK, imports OK, 41 MoE V2 tests collected, and scheduler tests
passed (`47 passed`).

## What Could Break

- MoE config loading could fail because main moved more classes behind
  registries and changed config encoding behavior; keep MoE config separate in
  the first pass to reduce this risk.
- Existing MoE YAMLs/scripts could silently bind to old fields such as
  `attention` instead of main's `sequence_mixer`.
- EP no-sync and rowwise FP8 paths could compile but route through the wrong
  CP/PP/DDP setup because main changed context-parallel and train-module setup
  signatures. MoE V2 should fail closed for CP rather than accidentally turning
  it on.
- Container/runtime imports could fail if main's torch 2.10/FA4 assumptions are
  mixed with branch torch 2.11/TE 2.14/FA4 beta assumptions without a deliberate
  final dependency choice.
- Checkpoint save/load could lose MoE optimizer state, FP8-only expert state,
  or topology-specific state if branch direct-save hooks are not integrated with
  main's checkpoint metadata/timing path.
- Scheduler behavior could change for old runs because both sides touched
  PowerLR, ComposableScheduler, and cosine-with-linear-decay semantics.
- Speed/MFU/FLOP metrics could be wrong after main's PP FLOP fix if MoE FLOP
  accounting is layered on the post-split model instead of the full model.
- Callback ordering could change final eval, checkpoint eval, W&B/console
  metrics, or async failure handling.
- Main's composable data loading and eval dependency updates could break branch
  train/eval scripts that assumed the older data loader shape.
- Main's FSDP-based/legacy MoE path could be broken if MoE V2 imports or config
  names replace legacy symbols too aggressively.
- Tests may pass on CPU while custom CUDA/NVSHMEM extensions still fail to
  build or import in the merged container.

## Verification Plan

Start with fast local checks:

```bash
python -m compileall src/olmo_core
python -m pytest src/test/optim/scheduler_test.py
python -m pytest src/test/train/train_module/transformer/config_test.py
python -m pytest src/test/nn/attention/attention_test.py
python -m pytest src/test/distributed/checkpoint
```

Then run MoE-focused checks:

```bash
python -m pytest src/test/nn/moe src/test/kernels src/test/nn/parallel
python -m pytest src/test/train/train_module/transformer
```

After CPU/import tests, use GPU smoke tests that cover:

- dense transformer train module;
- MoE V2 no-EP;
- sync EP;
- no-sync rowwise EP with `OLMO_USE_OWN_SYMM_MEM=1`;
- no-sync rowwise FP8;
- PP + MoE rowwise path;
- checkpoint save/load for MoE optimizer and FP8 expert weights.

Finally build or at least import-check the container/runtime stack:

```bash
python -c "import torch; import transformer_engine.pytorch; import flash_attn; import flash_attn.cute"
python -c "from olmo_core.kernels import grouped_mm, scaled_grouped_mm"
```

## Review Checklist Before The Real Merge

- Torch 2.11 / TE 2.14 / FA4 4.0.0b12 are hard MoE requirements.
- Identify one or two representative MoE training scripts that must keep
  loading after config registry changes.
- Decide whether branch `CosWithWarmupAndLinearDecay` semantics should override
  main or be retired.
- Decide whether `checkpoints_to_eval`, upcycling helpers, and compatibility
  checkpointer classes are still part of the branch surface or should move to
  scripts/utilities before upstreaming.
- Confirm which GPU smoke tests are available in the current environment before
  starting the real merge.

## Merge Log

- 2026-05-18: Review decisions recorded. Next step is to create a dedicated
  merge branch from `tianhua/olmoe-dev-v2` and merge `origin/main`.
- 2026-05-18: Created `/workspace/OLMo-core` branch
  `merge/main-into-olmoe-v2-2026-05-18` and started a merge from
  `origin/main` (`1af17a441`). Rerere was enabled before resolving conflicts.
- 2026-05-18: Resolved dependency/build conflicts by preserving MoE runtime
  requirements (`torch==2.11.0`, TE 2.14, FA4 4.0.0b12, branch grouped-GEMM
  behavior) while taking non-conflicting main additions such as Beaker/Gantry,
  eval, FA4/FLA extras, torchao, and Docker validation updates.
- 2026-05-18: Resolved config and transformer conflicts. Dense/main paths keep
  `sequence_mixer`, block patterns, Ulysses/ring CP styles, and registered
  train-module config behavior. MoE V2 keeps a separate train-module config,
  now builds from `sequence_mixer`, and still fails closed for CP.
- 2026-05-18: Resolved FLOP-accounting paths so configured models prefer
  global config FLOPs; pipeline train module captures FLOPs from the unsplit
  model before PP split.
- 2026-05-18: Resolved optimizer/scheduler conflicts by keeping the MoE
  optimizer export/path separate and adopting main optimizer registrations,
  Muon/NorMuon, Dion, PowerLR, and shared scheduler tests.
- 2026-05-18: Resolved trainer/callback/checkpoint conflicts. Main lifecycle
  changes, checkpoint timing, async bookkeeping joins, W&B close/finalize, and
  evaluator `perform_eval()` are kept; MoE direct checkpoint save/load hooks
  and checkpoint-eval workflow are preserved.
- 2026-05-18: All merge conflicts are staged. Fast syntax checks passed for the
  conflict-heavy Python files. Full import/runtime validation is currently
  blocked in this shell by missing project dependency `dataclass_extensions`.
- 2026-05-18: Cleaned up the merged scheduler file after review: removed the
  stale pre-main `ComposableScheduler`/`monkey_patch_decay` implementation that
  was shadowed by the registered `OverrideDecay` version, and removed a duplicate
  parent `__post_init__()` call in `CosWithWarmupAndLinearDecay`.
- 2026-05-18: Created merge commit `9f1ac1891` on branch
  `merge/main-into-olmoe-v2-2026-05-18`. This commit is ready for code review
  and environment-backed validation.
- Historical 2026-05-18 merge note: first local smoke against the old
  `OLMoE3-dev-260518-testrun.py` found
  environment drift (`dataclass-extensions` missing, Beaker client too old) and
  several merge compatibility issues. Installed `dataclass-extensions==0.5.0`,
  `beaker-py==2.6.0`, and `beaker-gantry==3.7.0` in the active conda env.
  Added scheduler backwards compatibility for legacy
  `ComposableSchedulerMonkeyPatchDecay` / `monkey_patch_decay`, restored the
  runtime `block.attention` alias for attention-backed `sequence_mixer`
  configs, removed two type-only import cycles, and unified the duplicate
  `TrainModuleConfig` definitions. `src/test/optim/scheduler_test.py -q` passes,
  and `torchrun --nproc-per-node 1 ... dry_run` prints a resolved config.
  Committed these fixes as `77fc28c26`.
- 2026-05-18: Full 8-rank local train smoke found that
  `MoEV2TransformerTrainModule` needed the new abstract
  `global_num_flops_in_batch()` method. Implemented it using the data loader's
  global token count and MoE V2 config-backed `num_flops_per_token()`. The exact
  command requested by the user completed distributed init, model/PP/EP setup,
  optimizer build, the trainer forward/backward dry-run, and real training
  through step 10 with throughput/MFU/FLOP metrics logged. The run was manually
  interrupted after verification; the temporary checkpoint directory from that
  interrupted save was removed. Committed the fix as `1bd5a7c8d`.
- 2026-05-18: Compared `origin/akshitab/olmoe-dev-v2` against current main and
  the old `origin/olmoe-dev-v2` snapshot. Selectively absorbed the still-useful
  MoE compatibility fixes in OLMo-core commit `b67592147`; left broad
  lint/format churn, old launch-script edits, and the generic dense `eval_only`
  CLI refactor out of this pass.
- 2026-05-18: Tightened two MoE policies after review. MoE/direct-save train
  modules now reject `save_async()` instead of pretending to provide async
  checkpointing, and MoE V2 FLOPs are counted from the global model config
  (`model.config.num_flops_per_token`) rather than from any model module before
  or after sharding.
- 2026-05-18: Fixed sparse checkpoint timing metrics in inconsistent-metrics
  mode. The reducer now gathers metric names per step, so
  `checkpoint/save_duration_s` is only logged on steps where a save actually
  happened instead of leaking the `ReduceType.max` missing-value sentinel
  (`-Infinity`) into W&B. Added a distributed regression test for sparse max
  metrics.
- 2026-05-18: Added a local PyTorch 2.11 compatibility patch for
  `streams::sync_dealloc`, whose fake implementation is missing in the runtime
  build but required by Inductor/AOTAutograd when compiling side-stream MoE
  paths. Also made `OLMO_RICH_LOGGING=0` force plain logging/tracebacks for
  easier distributed error reading.
- 2026-05-18: Fixed pre-train checkpoint metric logging order. W&B and Comet
  callbacks now initialize before the checkpointer callback, because the step-0
  pre-train checkpoint save flushes pending metrics and external metric sinks
  must already have called their init hooks.
- 2026-05-18: Re-applied main's overflow fix for FLOP progress metrics after
  the merge reintroduced MoE's raw `throughput/total flops` logging path. The
  speed monitor now keeps main's `throughput/total petaflops`, checkpoint eval
  records petaflops, and scalar metric conversion tolerates large Python ints.
- 2026-05-18: Investigated the PP compiled-backward failure where
  `testrun2-pp-bf16-recompute` hit
  `Index not registered in index_to_user_object_weakref`, while
  `testrun3-nopp-fp8-recompute` was fine. This points to a PP + compile stream
  registry issue, not FP8. We rejected disabling compile as the default fix:
  PP testrun variants remain compile-enabled, and OLMo now patches PyTorch's
  stream custom-op lookup path to provide stable per-process stream/event
  fallbacks when the private weakref table is missing at compiled-graph runtime.
  The shared template still accepts `OLMOE3_TESTRUN_USE_COMPILE` only as an
  emergency escape hatch; no-compile variants append `_nocompile` to their tag.
- 2026-05-19: Testruns 0-2 have been healthy so far, narrowing the next failure
  to the PP path. `testrun3-ep2-pp2-bf16-norecompute` completed the trainer
  dry-run and then failed during async bookkeeping with a Gloo size mismatch
  (`16 vs 12`), which matches PP ranks reducing different metric sets. Updated
  metric logging to check consistency per flush instead of caching the first
  answer, and updated the inconsistent reducer to gather the union of steps and
  metric names across ranks before building collective tensors. Added a
  distributed regression test for rank-local PP-style metrics and rank-local
  steps.
