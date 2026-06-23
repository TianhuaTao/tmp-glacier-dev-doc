# Torch Compile Embedding Backward Nondeterminism

Date: 2026-06-23

Status: Fix note / investigation record.

## Summary

The run-to-run divergence in the OLMoE3 debug/reproduce runs was traced to
`torch.compile(self.forward_embed)`, more specifically to compiled
`nn.Embedding` backward when token IDs repeat in the batch.

The first observed training difference is not in expert-parallel padding,
rowwise all-to-all, grouped GEMM, FA4, or the optimizer. In the failing
compiled path, the forward output remains deterministic, but the accumulated
gradient for `module.embeddings.weight` changes at the first resumed training
step. After that first optimizer update, the embedding weights differ and the
rest of the model gradually diverges.

Current operational decision:

- Keep global `torch.use_deterministic_algorithms(False)`.
- Keep `forward_embed` compiled by default for speed.
- Use `OLMO_COMPILE_FORWARD_EMBED=0` for reproducibility debugging when the
  embedding-gradient nondeterminism needs to be removed.
- Keep `OLMO_FA4_DETERMINISTIC=1` available for FA4-specific debugging.

## Symptom

Original launch shape:

```bash
torchrun --rdzv-endpoint=localhost:18395 --nproc-per-node 8 \
  /workspace/OLMo-core/src/scripts/train/OLMoE3-dev-260614-s002-reproduce.py \
  train OLMoE3-dev-260614-s002-reproduce localhost
```

The loss was usually identical at the first resumed step, but gradient norm
differed immediately. By the second step, loss also diverged. After more steps,
the runs could drift significantly and sometimes spike.

The initial suspicion was stale data from tail padding in EP symmetric buffers
leaking into Wgrad. FA4 backward nondeterminism was also considered because dQ
accumulation can involve atomics in some attention implementations.

## Debug Run Used

The faster debug model was used for most isolation work:

```text
/workspace/OLMo-core/src/scripts/train/OLMoE3-dev-260614-s002-debug.py
/workspace/checkpoint/OLMoE3-dev-260614-s002-debug_2048d2048a_8L2048M2048S_32E4K1S_p1/step500
```

For the key EP-elimination runs, `EP_DIM=1`, so `ep_config=None`. This means the
run used the no-EP path: no expert-parallel dispatch/combine buffers, no rowwise
EP symmetric capacity padding, and no EP tail rows.

## Evidence From Training Dumps

Full `_main_grad_fp32` dumps were collected for two repeated runs from the same
checkpoint:

```text
/workspace/tmp/olmo-full-grad-dumps/ep1-fa4det-fullgrad10A
/workspace/tmp/olmo-full-grad-dumps/ep1-fa4det-fullgrad10B
```

Environment highlights:

```bash
OLMO_FA4_DETERMINISTIC=1
OLMO_DEBUG_DUMP_FULL_GRADS=1
OLMO_DEBUG_DUMP_FULL_GRADS_RANKS=0
OLMO_DEBUG_DUMP_STEPS=501,502,503,504,505,506,507,508,509,510
```

Result:

- First exact gradient difference: step 501, before optimizer step.
- Only differing parameter at step 501: `module.embeddings.weight`.
- Step 501 embedding full-grad diff:
  - `max_abs=1.9073486328125e-06`
  - `l2=2.8378062779665925e-06`
  - `nonzero=1240`
  - `diff_rows=677`
  - top observed row included token id `5809`
- Steps 501-503 differed only in embeddings.
- From step 504 onward, all 105 parameters differed because previous optimizer
  updates had already changed model state.

This established that the first difference is pre-optimizer and localized to
the embedding weight gradient.

## What Was Ruled Out

### EP padding and rowwise EP

`EP_DIM=1` eliminates the EP runtime entirely for the key failing runs.
Additionally, focused audits and tests covered grouped GEMM and rowwise tail
handling:

- No-EP path has no capacity padding.
- Rowwise path uses counts/offsets to restrict valid rows.
- Tail-poison tests passed for grouped GEMM and rowwise paths.
- Existing no-EP and rowwise EP parity/smoke tests passed.

The first diff happening with `ep_config=None` is the strongest evidence: EP
padding cannot be the root cause of that run.

### FA4

FA4 deterministic support was wired through the OLMo FA4 dispatch:

```bash
OLMO_FA4_DETERMINISTIC=1
```

This passes `deterministic=True` to FA4 when the env var is set. The first diff
still appeared at `module.embeddings.weight`, not in a late attention parameter.
FA4 may still matter for other reproducibility questions, but it was not the
primary cause of this divergence.

### Optimizer compile

No-compile runs disabled both model and optimizer compile and were stable, so
compile was implicated broadly. However, the first difference appears before the
optimizer step, which rules out optimizer update code as the initiating source.

## Compile Isolation

Three paired A/B training comparisons were important:

1. Full compile, `EP_DIM=1`, FA4 deterministic:
   first diff at step 501 in `module.embeddings.weight`.

2. No compile:
   stable for 20 steps in total grad norm and per-parameter local grad norm
   dumps across all 8 ranks.

3. Compile enabled for the rest of the model, but `forward_embed` eager:
   stable for 10 steps in norms and sampled pre-optimizer grads.

The third comparison isolated the source to `torch.compile(self.forward_embed)`.

After the investigation, a fixed-default A/B check was also run with
`forward_embed` eager by default. It compared 320 dump files across ranks 0-7
and steps 501-520, and all files were exactly equal. Later, the operational
decision changed back to compile `forward_embed` by default for speed, with
`OLMO_COMPILE_FORWARD_EMBED=0` as the opt-out.

## Minimal Reproduction

The minimal local repro does not require DDP, MoE, FA4, optimizer state, or data
loading. It is enough to compile an embedding module and run repeated backward
passes with duplicate token IDs and identical upstream gradients.

Observed behavior:

| Module | Token IDs | Compile | Deterministic algorithms | Result |
| --- | --- | --- | --- | --- |
| `Embedding` | duplicates | off | off | stable |
| `Embedding` | duplicates | on | off | nondeterministic `emb.weight.grad` |
| `Embedding` | unique | on | off | stable |
| `Embedding -> scale -> RMSNorm` | duplicates | on | off | nondeterministic `emb.weight.grad` |
| `Embedding` | duplicates | on | on | stable |

Important detail: forward outputs were identical. The changing value was the
embedding weight gradient.

The repeated-ID condition matters because embedding backward has to accumulate
multiple activation-gradient rows into the same vocabulary row. If the
accumulation order is not fixed, floating-point roundoff produces bitwise
differences.

## PyTorch Context

Related upstream issue:

- [pytorch/pytorch#94855: torch.compile breaks reproducibility](https://github.com/pytorch/pytorch/issues/94855)

Relevant PyTorch CUDA source:

- [EmbeddingBackwardKernel.cu](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/EmbeddingBackwardKernel.cu#L367)

The PyTorch eager CUDA embedding backward has an atomic fast path. The source
comment says the fused kernel uses atomics and is nondeterministic, so it is
skipped when deterministic algorithms are requested. This matches the local
repro: `torch.use_deterministic_algorithms(True)` makes the compiled duplicate
ID embedding repro stable.

The exact upstream line numbers may move on `main`, so treat the link as a
pointer to the embedding backward implementation and re-check current source
before citing it in a permanent report.

## Flash Attention Backward Context

Flash attention backward was a reasonable suspect at the start of the
investigation. Some flash-attention backward implementations have
nondeterministic accumulation paths, especially for gradients such as dQ where
multiple work items may contribute to the same output location. In practice this
often shows up as atomic-reduction or reduction-order sensitivity.

For this investigation, FA4 was controlled with:

```bash
OLMO_FA4_DETERMINISTIC=1
```

The OLMo FA4 dispatch now threads this setting into the FA4 call as the
`deterministic` argument. With that enabled, the first training diff still
appeared before the optimizer step and only in `module.embeddings.weight`. That
rules out FA4 as the initiating cause for this specific divergence.

The distinction is important:

- FA4 backward can still be a valid reproducibility concern in other runs.
- `OLMO_FA4_DETERMINISTIC=1` should stay in reproducibility/debug launches when
  attention nondeterminism is not the thing being tested.
- The divergence documented here remains reproducible with FA4 deterministic
  enabled and `EP_DIM=1`, and the minimal repro needs no attention code at all.

## Tried Solutions

### `OLMO_FA4_DETERMINISTIC=1`

Useful and kept. It removes FA4-specific nondeterminism from the suspect set,
but it does not fix compiled embedding backward nondeterminism.

### Disable all compile

Works for reproducibility. Too expensive as a default because it removes model
and optimizer compile benefits.

### Keep only `forward_embed` eager

Works for reproducibility and keeps the rest of model/optimizer compile enabled.
This is the best targeted debug option:

```bash
OLMO_COMPILE_FORWARD_EMBED=0
```

or:

```bash
OLMO_DEBUG_SKIP_FORWARD_EMBED_COMPILE=1
```

### Global deterministic algorithms

Works for the minimal compiled embedding repro:

```python
torch.use_deterministic_algorithms(True)
```

But it is a broad switch and can slow down other operations or change kernel
selection globally. It is not the current operational choice.

### Compile `forward_embed`, deterministic algorithms off

This keeps the speedup, but preserves the known small run-to-run differences in
embedding weight gradients when token IDs repeat. This is the current speed-first
default after discussion.

## Microbenchmark Results

Shape used:

```text
batch=8
seq=2048
d_model=2048
vocab=100352
duplicate token IDs injected
```

Embedding-only forward/backward:

| Mode | Deterministic algorithms | Mean time | Slowdown |
| --- | --- | ---: | ---: |
| eager | off | 1.16 ms | 1.00x |
| eager | on | 1.37 ms | 1.18x |
| compiled | off | 1.17 ms | 1.00x |
| compiled | on | 4.05 ms | 3.46x |

`forward_embed`-like path (`Embedding -> scale -> RMSNorm`):

| Mode | Deterministic algorithms | Mean time | Slowdown |
| --- | --- | ---: | ---: |
| eager | off | 2.11 ms | 1.00x |
| eager | on | 2.29 ms | 1.08x |
| compiled | off | 1.35 ms | 1.00x |
| compiled | on | 4.45 ms | 3.30x |

Interpretation:

- Global deterministic algorithms are expensive for the compiled embedding
  backward path.
- Leaving `forward_embed` eager is a targeted reproducibility mitigation.
- Compiling `forward_embed` with deterministic algorithms off is the speed-first
  choice, but not bitwise reproducible when duplicate token IDs exist.

## Current Code Switches

`OLMoDDPModel.apply_compile()` currently compiles `forward_embed` by default:

```bash
# default: compile forward_embed
OLMO_COMPILE_FORWARD_EMBED unset

# opt out for reproducibility/debugging
OLMO_COMPILE_FORWARD_EMBED=0
```

The explicit debug opt-out also works:

```bash
OLMO_DEBUG_SKIP_FORWARD_EMBED_COMPILE=1
```

Global deterministic algorithms are not enabled by this code path.

## Useful Dump Controls

The investigation added dump controls to make future comparisons direct:

```bash
OLMO_DEBUG_DUMP_DIR=/workspace/tmp/olmo-debug-dumps
OLMO_DEBUG_RUN_ID=my-run-id
OLMO_DEBUG_DUMP_STEPS=501,502,503
OLMO_DEBUG_DUMP_GRADS=1
OLMO_DEBUG_DUMP_LOGITS=0
OLMO_DEBUG_DUMP_SAMPLE_SIZE=128
```

For full per-parameter gradient tensors:

```bash
OLMO_DEBUG_DUMP_FULL_GRADS=1
OLMO_DEBUG_DUMP_FULL_GRADS_RANKS=0
```

For optimizer grad norm payloads:

```bash
OLMO_DDP_DEBUG_GRAD_NORMS=0
OLMO_DDP_DEBUG_GRAD_NORMS_RANKS=all
```

## Recommended Debug Recipes

Speed-first normal run:

```bash
OLMO_FA4_DETERMINISTIC=1
# leave OLMO_COMPILE_FORWARD_EMBED unset
```

Reproducibility isolation run:

```bash
OLMO_FA4_DETERMINISTIC=1
OLMO_COMPILE_FORWARD_EMBED=0
```

Most conservative compile isolation:

```bash
OLMO_DEBUG_SKIP_BLOCK_COMPILE=1
OLMO_DEBUG_SKIP_TBO_LAST_STEP_COMPILE=1
OLMO_DEBUG_SKIP_FORWARD_EMBED_COMPILE=1
```

Avoid using global deterministic algorithms as the first-line fix unless the
goal is to validate PyTorch kernel behavior itself:

```python
torch.use_deterministic_algorithms(True)
```

## Takeaways

- First check whether the first differing gradient is pre-optimizer. If yes,
  optimizer compile is not the initiating source.
- If only `module.embeddings.weight` differs at the first step, suspect compiled
  embedding backward with repeated token IDs.
- Unique token IDs are not enough to reproduce the issue; repeated token IDs are
  essential.
- Forward logits or loss matching at step 1 does not prove backward is identical.
- EP padding bugs remain worth testing in general, but `EP_DIM=1` is a decisive
  way to remove them from this specific failure.
- The speed/reproducibility tradeoff is now explicit:
  compile `forward_embed` for speed, or set `OLMO_COMPILE_FORWARD_EMBED=0` for
  bitwise reproducibility debugging.
