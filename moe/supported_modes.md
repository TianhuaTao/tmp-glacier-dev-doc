# MoE V2 Supported-Mode Snapshot

Date: 2026-06-23

## Status

Snapshot. This file is meant for debugging triage, not as a permanent support
contract. MoE V2 modes change quickly. If this table disagrees with code, trust
the code and update this snapshot.

Validate current behavior against:

- `OLMo-core/src/olmo_core/nn/ddp/block.py`
- `OLMo-core/src/olmo_core/nn/ddp/model.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_config.py`
- `OLMo-core/src/olmo_core/train/train_module/transformer/moe_train_module.py`
- `dev_notes/expert_parallel/forward_paths/moe_block_forward_paths.md`

## Identify The Run

The usual switches are:

```text
EP enabled:
  ep_config is not None
  training scripts often use EP_DIM != 1

EP path:
  block.ep.path == sync_1d
  block.ep.path == no_sync_1d
  block.ep.path == rowwise_nvshmem
  block.ep.path == rowwise_tma_ibgda
  block.ep.path == wave_mega

No-sync EP:
  block.ep.no_sync is True

Rowwise FP8:
  block.rowwise_fp8 is not None
  block.rowwise_fp8.enabled=True

TBO:
  model.tbo=True
  block.ep.schedule == tbo
  supported only with path == rowwise_nvshmem

PP:
  pp_config is not None

CP:
  cp_config is not None
  currently use Ulysses CP for MoE V2 training paths

Symmetric-memory backend:
  OLMO_USE_OWN_SYMM_MEM=1  # OLMo-owned, default
  OLMO_USE_OWN_SYMM_MEM=0  # Torch private symmetric-memory backend
```

## Status Terms

- `Current`: expected current path.
- `Controlled`: useful for controlled/debug runs, not a broad default.
- `Legacy`: still present, but not the preferred direction.
- `Fails closed`: code intentionally raises or rejects the combination.
- `Paused`: investigation intentionally stopped.
- `Not supported`: no current implementation path.

## Mode Matrix

`PP` means pipeline parallelism. A `Yes` in that column means the mode is
intended to compose with the custom PP train-module path, not that every PP
schedule or model size was recently tested.

| Scenario | Precision | EP path | TBO | PP | Symmetric memory | Status | First place to verify |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Local MoE, no EP | BF16 | no EP | No | Yes | none | Current baseline | `no_ep.py`, forward path map |
| Sync 1D EP | BF16 | `sync_1d` | No | Yes | none | Current / eval fallback | `ep_sync_1d.py`, `block.py` |
| Legacy no-sync 1D EP | BF16 | `no_sync_1d` | No | No for PP | Torch symm required | Legacy | `ep_no_sync_1d.py`, OLMo-vs-Torch note |
| No-sync rowwise EP | BF16 | `rowwise_nvshmem` | No | Yes | OLMo-owned preferred/current; Torch only as fallback/comparison | Current production no-sync direction | `ep_no_sync_rowwise.py` |
| No-sync rowwise EP + TBO | BF16 | `rowwise_nvshmem` | Yes | Yes | OLMo-owned current | Current | `ep_no_sync_tbo_rowwise.py`, TBO ordering note |
| TMA/IBGDA rowwise EP | BF16 | `rowwise_tma_ibgda` | No | Experimental | TMA/IBGDA extension + symmetric scratch | Experimental opt-in | `ep_no_sync_tma_ibgda.py`, TMA handoff |
| Wave/Mega EP | BF16 | `wave_mega` | No | No | OLMo symmetric peer workspaces | Experimental forward-only / no-grad | `ep_wave.py`, HybridEP wave design |
| Rowwise EP | FP8/MXFP8 | `rowwise_nvshmem` | No | Controlled | OLMo-owned current | Controlled | FP8 no-TBO assessment, fused-autograd note |
| Rowwise EP + TBO | FP8/MXFP8 | `rowwise_nvshmem` | Yes | No | OLMo-owned would be required | Fails closed | forward path map, FP8 no-TBO assessment |
| Static CUDA graph rowwise path | BF16 first, FP8 structurally considered | rowwise no-sync | No | No | OLMo-owned | Paused | static CUDA graph progress note |

## CP Support Snapshot

CP is a sequence/context model-parallel axis. It is not data-loader DP. CP ranks
in the same CP group should receive the same instance and split the sequence
dimension.

| Scenario | CP style | EP path | PP | Status | First place to verify |
| --- | --- | --- | --- | --- | --- |
| CP + synced EP | Ulysses | non-rowwise sync | No | Current | `moe/context_parallel.md`, CP tests |
| CP + rowwise no-sync EP | Ulysses | rowwise no-sync | No | Current / controlled | `moe/context_parallel.md`, rowwise CP train-module test |
| CP + synced EP + PP | Ulysses | non-rowwise sync | Yes | Current / controlled | `moe/context_parallel.md`, 8-GPU CP+EP+PP smoke |
| CP + rowwise no-sync EP + PP | Ulysses | rowwise no-sync | Yes | Current / controlled | `moe/context_parallel.md`, 8-GPU rowwise CP+EP+PP smoke |
| CP + legacy non-rowwise no-sync EP | Ulysses | non-rowwise no-sync | Any | Fails closed | train module validation |
| CP + TBO | Ulysses | any EP path | Any | Fails closed | train module validation |
| CP eval/PPL | Ulysses | any EP path | Any | Not supported | `eval_batch()` validation |

The `OLMoE3-dev-260623-testrun.py` family exposes
`OLMOE3_TESTRUN_CP_DIM`; `testrun11-nopp-cp2-ep4-bf16-norecompute` is the
current folded CP+EP launch wrapper.

CP support is currently a functional/topology baseline, not a throughput-tuned
path. The long CP testrun completed, but FLOPs/MFU were much lower than the
matched non-CP run. Expect substantial optimization headroom; bandwidth and
communication overlap are the main known bottlenecks.

## Backend Rules Of Thumb

Use OLMo-owned symmetric memory for current rowwise work:

```bash
OLMO_USE_OWN_SYMM_MEM=1
```

Use Torch symmetric memory only for the legacy no-sync 1D path or backend
comparison:

```bash
OLMO_USE_OWN_SYMM_MEM=0
```

Important constraints:

- OLMo-owned symmetric memory is the current production direction for rowwise
  EP no-sync.
- Legacy no-sync 1D `all_to_all_vdev` requires Torch symmetric memory.
- PP + EP no-sync should use OLMo-owned rowwise symmetric memory; the train
  module rejects the legacy Torch backend with PP because allocation/rendezvous
  can hang when stages allocate unevenly.
- Rowwise FP8 TBO is not a "maybe slow" mode. It is intentionally disabled
  until per-lane FP8 q/scale buffer contracts exist.
- TBO is only a supported EP schedule for `rowwise_nvshmem`; the config rejects
  `sync_1d`, `no_sync_1d`, `rowwise_tma_ibgda`, and `wave_mega` with TBO.
- `rowwise_tma_ibgda` is runnable only as an experimental BF16 rowwise
  transport replacement. It is not the default.
- `wave_mega` is an experimental BF16 forward-only/no-grad bring-up path. It is
  not a training backend until backward exists.
- For CP, prefer Ulysses. Ring CP depends on ring-flash-attn and is not the
  current MoE V2 training target.

## When Updating This File

Keep this file short. If a row needs more than one sentence of caveat, link to a
specific note instead of growing the table.

Good update triggers:

- a mode changes from fails-closed to controlled/current
- a legacy mode is removed
- a new backend becomes the default
- PP compatibility changes
- CP compatibility changes
- rowwise FP8 TBO gets per-lane q/scale buffers
