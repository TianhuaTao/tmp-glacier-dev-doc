# LC FA4 Intra-Doc Attention Workload Imbalance

Date: 2026-06-28

Status: Current assessment / benchmark result

## Purpose

Document an investigation into OLMoE3 long-context rank-to-rank power imbalance
when intra-document masking is enabled with FA4 full attention.

The observed symptom was that some GPU ranks reached roughly 1000W+ while other
ranks stayed around 800W+, and the hot ranks changed across steps. A plausible
cause is that different ranks receive different packed-document layouts inside
the same 64k token microbatch. With intra-document masking, FA4 sees document
boundaries and runs attention per document; fewer longer documents can be more
expensive than many shorter documents even when total tokens are fixed.

## Code Path

The OLMoE3 long-context script enables intra-document masking:

```text
OLMo-core/src/scripts/train/OLMoE3-dev-260614-s002-long-context.py
INTRA_DOCUMENT_MASKING = True
```

The relevant attention configuration is `FusedAttentionV2` with FA4, RoPE, QK
norm, and sliding-window attention in the training config. For this benchmark,
sliding-window attention was intentionally disabled so the effect of packed
document lengths on regular/full causal attention could be isolated.

The intra-document metadata flows as:

```text
dataset doc_lens
  -> collator padded doc_lens/max_doc_lens
  -> Transformer._prepare_inputs cu_doc_lens/max_doc_len
  -> FusedAttentionV2.forward
  -> FlashAttention4Backend.forward
  -> dispatch_flash_attn_4(cu_seqlens=cu_doc_lens, max_seqlen=max_doc_len)
```

RoPE also uses `cu_doc_lens` to reset positions per document. Therefore a
packed 64k sequence with intra-document masking is not equivalent to one 64k
attention problem unless it actually contains one 64k document.

## Work Model

For full causal attention, the rough document-level attention work is:

```text
sum_i L_i * (L_i + 1) / 2
```

where `L_i` is a document length inside the packed sequence.

For a fixed 64k token total:

- many ~4k docs have much less attention work than one 64k doc;
- a few ~32k docs are much closer to one 64k doc;
- no intra-document masking is effectively one 64k attention problem.

This means rank-local document-length distribution can create rank-local FA4
attention runtime differences even when every rank has exactly 64k tokens.

## Related Work

Section 6.4.2, "Dynamic Context Parallelism for Packed Sequences", of
arXiv:2603.07685 describes the same root issue for packed sequence training:
fixed total tokens per packed sample do not imply fixed attention compute,
because compute depends on the sub-sequence length distribution.

The paper's proposed Dynamic Context Parallelism is a CP-aware mitigation rather
than just the observation. It dynamically chooses effective context-parallel
degree for packed samples, so shorter/easier packed samples avoid paying
unnecessary CP communication while longer packed samples can still use more CP.

This note's benchmark isolates the local FA4 attention part without context
parallelism. It validates the same packed-document workload mechanism, but does
not evaluate the paper's Dynamic-CP scheduling policy.

Reference:

```text
https://arxiv.org/abs/2603.07685
```

## Benchmark

Benchmark script:

```text
OLMo-core/src/scripts/train/fa4_intra_doc_attention_bench.py
```

Full run command:

```bash
cd /workspace/OLMo-core
PYTHONPATH=src torchrun --standalone --nproc-per-node=8 \
  src/scripts/train/fa4_intra_doc_attention_bench.py
```

Defaults used for the recorded run:

- sequence length: 65536
- mode: forward + backward
- warmup: 3 iterations
- timed iterations: 5
- attention: `FusedAttentionV2`
- backend: FA4
- sliding window: disabled
- dtype: bfloat16
- `d_model=2048`, `d_attn=4096`, `n_heads=32`, `n_kv_heads=8`, `head_dim=128`
- RoPE theta: 500000
- QK norm: enabled
- input: random token IDs embedded to activations
- rank layouts: jittered independently by rank

The benchmark writes one independent rank-local attention workload per GPU and
compares ranks. It does not shard one attention operation across the 8 GPUs.

The raw run log was treated as a local benchmark artifact rather than a
versioned record. The summary table below is the durable result; rerun the
command above to regenerate raw per-rank output.

## Results

Mean time is the average over 5 timed iterations after warmup.

| Case | Avg ms | Fastest rank | Slowest rank | Rank spread | Work ratio range |
| --- | ---: | ---: | ---: | ---: | ---: |
| short ~4k docs + intra-doc | 34.98 | r1 34.70 ms | r3 35.32 ms | 1.018x | 0.0601-0.0674 |
| mid ~16k docs + intra-doc | 49.97 | r1 47.10 ms | r5 51.58 ms | 1.095x | 0.2196-0.2684 |
| long ~32k docs + intra-doc | 72.12 | r1 69.64 ms | r2 75.66 ms | 1.086x | 0.5001-0.5266 |
| one 64k doc + intra-doc | 114.04 | r1 112.15 ms | r2 116.03 ms | 1.035x | 1.0000 |
| 64k no intra-doc | 115.54 | r6 112.96 ms | r2 117.27 ms | 1.038x | 1.0000 |

Across intra-document cases, work ratio and runtime were almost perfectly
correlated in this run:

```text
Pearson correlation(work_ratio, mean_ms) ~= 0.999
```

## Interpretation

The benchmark strongly supports the core mechanism: with FA4 full attention and
intra-document masking, document boundaries materially change runtime at fixed
64k token count. Many short documents are much cheaper than fewer long
documents, and one 64k document is essentially the same workload as no
intra-document masking.

The measured per-rank imbalance inside one jittered case was modest in this
isolated attention benchmark:

- about 1.8% spread for short documents;
- about 9.5% spread for mid documents;
- about 8.6% spread for long documents;
- about 3-4% spread when all ranks have the same 64k attention work.

So document-length distribution can explain rank-level FA4 attention imbalance,
but the observed 1000W vs 800W power split may require more than this isolated
effect:

- real training batches may have more extreme rank-to-rank doc-length variance;
- sliding-window/full-layer mixtures change which layers expose this effect;
- MoE routing and expert-parallel communication can add independent imbalance;
- system-level GPU/thermal/power variation can layer on top;
- full-model recompute and projection/MLP work may amplify or hide attention
  timing differences.

## Follow-Up Checks

Useful controls for future runs:

```bash
# Same benchmark, but force identical packed docs across ranks.
PYTHONPATH=src torchrun --standalone --nproc-per-node=8 \
  src/scripts/train/fa4_intra_doc_attention_bench.py \
  --same-docs-across-ranks

# Isolate forward-only FA4 behavior.
PYTHONPATH=src torchrun --standalone --nproc-per-node=8 \
  src/scripts/train/fa4_intra_doc_attention_bench.py \
  --mode forward
```

For production diagnosis, log or sample per-rank `doc_lens`, `max_doc_len`, and
the attention work estimate during actual LC training steps, then compare those
against per-rank power and step-local NVTX timing.
