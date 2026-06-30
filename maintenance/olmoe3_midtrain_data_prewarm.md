# OLMoE3 Midtrain Data Prewarm

Date: 2026-06-26

Status: Current reference

## Purpose

Use the standalone prewarm script when the OLMoE3 midtraining debug run appears
stuck while logging `Gathering instance indices ...` for many `.npy` files.

The prewarm separates data-cache materialization from distributed training, so
the GPU job does not sit inside process-group initialization while rank 0 scans
the midtraining source mixture.

## Current Command

For the local single-node command shape:

```bash
torchrun --rdzv-endpoint=localhost:18396 --nproc-per-node 8 \
  /workspace/OLMo-core/src/scripts/train/OLMoE3-dev-260614-s002-midtrain.py \
  train OLMoE3-dev-260614-s002-midtrain-debug localhost
```

warm the data cache first with:

```bash
cd /workspace
python /workspace/OLMo-core/src/scripts/data/prewarm_olmoe3_midtrain_data.py \
  --work-dir /workspace/dataset-cache \
  --data-prep-workers 32 \
  --progress-interval 30 \
  --index-source metadata
```

If intentionally mirroring the train script's `local` cluster branch, use:

```bash
python /workspace/OLMo-core/src/scripts/data/prewarm_olmoe3_midtrain_data.py \
  --local-work-dir
```

## What Prewarm Does

Prewarm does not tokenize raw text and does not copy the dataset.

It performs the data-index preparation that the training script would otherwise
do on rank 0:

- Reads the midtraining source-mixture YAML.
- Rewrites `gs://ai2-llm` and `s3://ai2-llm` paths to
  `/weka/oe-training-default/ai2-llm` when available.
- Resolves source globs and computes token availability from file sizes.
- Allocates the requested token schedule across source ratios and paths.
- Builds missing `dataset-common/mixture-instance-indices-8192-<hash>.npy`
  sidecar files.
- Optionally builds the epoch-1 global index, named like
  `global_indices_dataset_size...epoch1_seed34521_v1.npy`.

The sidecar files contain sampled document-bounded chunk spans as
`(start_token, end_token)` pairs. They let later training starts reuse the
cache instead of rescanning the source `.npy` files.

## Current Bottleneck

The original prewarm used the default local-file behavior from
`iter_document_indices()`: for local Weka `.npy` files, it memory-mapped the
token array and found EOS positions by scanning the full array.

That is correct, but slow for large shards. In the observed run, all 8 workers
were in uninterruptible Weka page-fault wait:

```text
D+ / folio_wait_bit_common
```

They were scanning adjacent `nemotron-synth-qa` shards, each about 14-15 GiB.
CPU utilization was only about 4-5% per worker, so the bottleneck was Weka
read/page-fault throughput, not CPU.

All 13,017 local Weka `.npy` files resolved from this recipe had sibling
`.csv.gz` document-boundary metadata. Using that metadata avoids scanning the
full token arrays just to find document boundaries. One `nemotron-synth-qa`
shard with about 14.9 GiB of token data and a 263 MiB metadata file processed in
about 19 seconds through the metadata path.

If a prewarm is already running on the old array-scan path and appears stuck on
large files, stop it and restart with `--index-source metadata`. Completed
sidecars are safe to reuse because writes go through temp files and then
replace the final path. Do not delete `/workspace/dataset-cache`.

## Why The Training Run Looked Stuck

The log line:

```text
Gathering instance indices for '.../part-127-00000.npy'...
```

means the last path was submitted for index gathering. After that, the worker
pool can continue scanning for a long time with little visible progress unless
progress logging is enabled.

In the observed cold-cache run, the selected mixture had many missing sidecars:
roughly 12,197 selected paths, 2,403 reusable sidecars, and 9,794 missing
sidecars. More than 4,000 new sidecars appeared under
`/workspace/dataset-cache/dataset-common` before the distributed job timed out.

The failure:

```text
Timed out waiting 900000ms for send operation to complete
```

is a 15-minute Gloo timeout. It does not necessarily mean the data scan is
wrong. It can happen because nonzero ranks are waiting in distributed setup
while rank 0 is still preparing the data cache.

## Added Progress Logging

`NumpyFSLDatasetMixture._write_document_indices` now supports periodic progress
logging controlled by `OLMO_DATA_PREP_PROGRESS_INTERVAL`, with elapsed time,
rate, ETA, and the latest completed file.

The prewarm script exposes that as:

```bash
--progress-interval 30
```

Use a smaller interval for more chatty debugging, or set it to `0` to disable
periodic progress logs.

## Metadata Index Mode

`segment_documents_into_instances()` now accepts `use_array_if_local`.

`NumpyFSLDatasetMixture._write_document_indices()` reads
`OLMO_DATA_PREP_USE_ARRAY_IF_LOCAL`:

- unset or `auto`: keep the library default.
- `true`: scan local `.npy` arrays for EOS.
- `false`: use sibling `.csv.gz` document-boundary metadata.

The standalone prewarm script exposes this as:

```bash
--index-source metadata
```

For this recipe, metadata mode should be preferred. Use `--index-source array`
only when validating the metadata against the source arrays, or
`--index-source auto` when intentionally preserving the old library behavior.

## Why This Is Not The Pretraining Mix Path

The pretraining script:

```text
/workspace/OLMo-core/src/scripts/train/OLMoE3-dev-260614-s002.py
```

uses a static `DataMix.OLMo_mix_0925` recipe with a fixed list of 950 token-file
paths.

The midtraining script:

```text
/workspace/OLMo-core/src/scripts/train/OLMoE3-dev-260614-s002-midtrain.py
```

uses `SourceMixtureDatasetConfig` over:

```text
/workspace/OLMo-core/src/olmo_core/data/source_mixtures/OLMo3-32B-midtraining-modelnamefilter.yaml
```

That is a runtime 100B-token allocation across 61 source entries with target
ratios. The midtraining mix is more targeted than the pretraining mix, including
reasoning, math, code, instruction and FLAN-style data, synthetic QA, PDFs,
Reddit rewrites, and selected web-category slices.

The midtraining recipe could eventually be frozen into a static preprocessed
mix, but the current run materializes its sampled source allocation and cache at
runtime. The prewarm script preserves that behavior while avoiding a distributed
training timeout during cold-cache setup.

## Verification

The data-prewarm changes were syntax checked with:

```bash
python -m py_compile \
  /workspace/OLMo-core/src/olmo_core/data/utils.py \
  /workspace/OLMo-core/src/olmo_core/data/numpy_dataset.py \
  /workspace/OLMo-core/src/scripts/data/prewarm_olmoe3_midtrain_data.py
```

The standalone script help path was checked with:

```bash
python /workspace/OLMo-core/src/scripts/data/prewarm_olmoe3_midtrain_data.py --help
```

A tiny synthetic smoke test under `/tmp/olmo-prewarm-smoke` created a mixture
sidecar and an epoch-1 global index.

The metadata and array paths were also checked on a toy token file and produced
identical `(start_token, end_token)` spans.
