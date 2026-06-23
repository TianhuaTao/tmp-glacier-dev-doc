# MoE V2 Context Parallelism

Date: 2026-06-10

## Status

Current implementation note. This describes the MoE V2 CP topology in the
current branch and the support envelope that has been exercised by tests.

Main code:

```text
OLMo-core/src/olmo_core/train/train_module/transformer/moe_train_module.py
OLMo-core/src/olmo_core/nn/transformer/model.py
OLMo-core/src/olmo_core/nn/moe/v2/model.py
OLMo-core/src/olmo_core/nn/moe/v2/block.py
OLMo-core/src/olmo_core/train/train_module/transformer/pipeline/pipeline_schedule.py
```

Related tests and scripts:

```text
OLMo-core/src/test/nn/moe/v2_context_parallel_test.py
OLMo-core/src/scripts/train/OLMoE3-dev-260623-testrun.py
OLMo-core/src/scripts/train/OLMoE3-dev-260623-testrun11-nopp-cp2-ep4-bf16-norecompute.py
```

## Short Answer

MoE V2 supports Ulysses context parallelism as a sequence/context model-parallel
axis. CP is not a data-loader axis: ranks in the same CP group receive the same
instances and split the sequence dimension.

For MoE, CP is folded together with dense DP when building expert parallel
groups. This means EP workers are shared by the DP x CP pool instead of being
split into independent EP groups per CP rank. For example, `CP=2, EP=4` uses
4 GPUs per PP stage, not 8.

The supported direction is:

```text
full sequence batch
  -> CP shards input ids / labels / RoPE buffers
  -> attention communicates over CP
  -> router sees CP-local tokens
  -> EP dispatch uses folded ep_mp
  -> experts compute local routed tokens
  -> LM head computes local CP loss/logits
```

No MoE forward path should gather the full sequence before routing. That would
defeat the memory purpose of CP and add unnecessary communication.

## Mesh Layout

MoE V2 now builds a dense mesh and a MoE mesh:

```text
dense mesh:
  (pp?, dp, cp?)

moe mesh:
  (pp?, ep_dp, ep_mp)
```

The dense mesh keeps CP visible to attention and input preparation. The MoE mesh
folds the dense `dp x cp` pool into expert groups:

```text
per_pp_world = world_size / pp
dense_dp     = per_pp_world / cp
folded_dp_cp = dense_dp * cp
ep_dp        = folded_dp_cp / ep
ep_mp        = ep
```

Example without PP:

```text
world = 4, CP = 2, EP = 4

dense mesh:
  (dp=2, cp=2)

moe mesh:
  (ep_dp=1, ep_mp=4)
```

Both CP ranks participate in the same EP-MP dispatch group, so expert workers
receive routed tokens from the folded DP x CP pool.

## Process Groups

The important process groups are:

```text
dp_group:
  dense_mesh["dp"].get_group()
  data loading and data-parallel batch accounting; excludes CP

cp_group:
  dense_mesh["cp"].get_group()
  attention/model CP communication

dense_dp_cp_group:
  dense_mesh flattened over ("dp", "cp")
  dense parameter gradient synchronization and PP scalar metric reduction

ep_mp_group:
  moe_mesh["ep_mp"].get_group()
  token dispatch/combine across expert-model-parallel ranks

ep_dp_group:
  moe_mesh["ep_dp"].get_group()
  expert parameter gradient synchronization
```

The DDP wrapper receives explicit process groups. Dense/non-EP parameters reduce
over `dense_dp_cp_group`; expert-sharded parameters reduce over `ep_dp_group`.

## Model And Pipeline Wiring

The train module applies CP after PP splitting and before EP/DDP wrapping:

```text
optional PP split
  -> apply PP to local model parts
  -> apply CP to local model parts
  -> apply EP to MoE blocks/experts
  -> init weights and prewarm buffers
  -> wrap with MultiGroupDDP
```

Without PP, the model's `_prepare_inputs()` shards `input_ids`, `labels`, and
RoPE buffers using the CP load balancer.

With PP, only the first stage owns token IDs. The train module pre-shards
`input_ids` and `labels` at the pipeline boundary, then passes:

```text
cp_already_sharded=True
cp_original_seq_len=<full sequence length>
```

through the custom pipeline schedule. Later PP stages use this metadata to avoid
re-sharding activations while still constructing RoPE buffers for the original
full sequence.

## Attention Backend

Use Ulysses CP for current MoE V2 training scripts. Ulysses shards the sequence
contiguously, uses all-to-all to swap between context-parallel and
head-parallel layouts, runs the normal attention backend, and all-to-alls back.

This composes with flash-style attention backends that support the local
attention call. Ring CP is not the current MoE V2 target; ring depends on
ring-flash-attn support and has a narrower backend envelope.

## Performance Status

CP is currently implemented for correctness and topology coverage, not for peak
throughput. The `testrun11-nopp-cp2-ep4-bf16-norecompute` run completed and the
loss looked reasonable against the matched non-CP run, but per-device FLOPs/MFU
were much lower with CP enabled.

Treat the current CP numbers as a functional baseline. There is likely large
room for improvement in the Ulysses all-to-all path, attention overlap, EP
dispatch/combine overlap, buffer reuse, and scheduling. The current blocker is
bandwidth pressure: CP adds sequence/head-layout communication and currently
does not hide enough of that traffic behind compute. Optimizing this is
intentionally deferred until the correctness and topology matrix is stable.

## Support Envelope

Currently exercised:

- CPU topology tests for CP+DP, CP+EP, CP+PP, and CP+EP+PP.
- CP+EP folded logits parity against a non-CP EP reference.
- CP+EP full-model CUDA forward/backward.
- CP+rowwise EP no-sync CUDA forward/backward.
- Train-module CP+rowwise EP no-sync.
- 8-GPU `PP=2, CP=2, EP=4` train-module smokes for synced EP and rowwise
  EP no-sync.

Supported or controlled:

- Ulysses CP with synchronized 1D EP.
- Ulysses CP with rowwise EP no-sync.
- Ulysses CP with PP through the custom pipeline schedule.

Fails closed or not implemented:

- CP + legacy non-rowwise EP no-sync.
- CP + TBO.
- CP eval/PPL in `eval_batch()`.
- TP + MoE V2 remains unsupported.

## Training Script Surface

The `OLMoE3-dev-260623-testrun.py` family has an opt-in CP knob:

```bash
OLMOE3_TESTRUN_CP_DIM=2
```

The current wrapper for folded CP+EP launch testing is:

```text
OLMo-core/src/scripts/train/OLMoE3-dev-260623-testrun11-nopp-cp2-ep4-bf16-norecompute.py
```

It sets:

```text
CP=2
EP=4
PP=1
BF16
no recompute
```

## Debugging Checklist

When CP + MoE fails, check these first:

- Is `cp_config` Ulysses and `degree > 1`?
- Does sequence length divide cleanly for the CP load balancer?
- Are attention heads divisible by CP for Ulysses all-to-all?
- Is `ep_mp_group` formed from the folded DP x CP pool, not split per CP rank?
- Are dense parameters reducing over `dense_dp_cp_group`?
- Are expert parameters reducing over folded `ep_dp_group`?
- With PP, are `cp_already_sharded` and `cp_original_seq_len` present in
  pipeline microbatch kwargs?
- Is the run accidentally using legacy non-rowwise no-sync EP, TBO, or eval?

## Remaining Parity Work

The current parity test compares logits. Useful next checks are:

- LM loss parity against non-CP references.
- Dense gradient parity after DP x CP reduction.
- Expert gradient parity through folded EP.
- Router auxiliary metric parity.
