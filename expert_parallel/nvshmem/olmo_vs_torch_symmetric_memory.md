# OLMo-Owned vs Torch Symmetric Memory

Date: 2026-05-12

## Status

Current reference. This note compares the two symmetric-memory paths that can
back MoE EP no-sync communication.

Related notes:

- `dev_notes/expert_parallel/nvshmem/rowwise_dispatch_combine_get_put.md`
- `dev_notes/expert_parallel/nvshmem/bootstrap_world_and_teams.md`
- `dev_notes/expert_parallel/nvshmem/ibgda_put_source_memory_requirement.md`
- `dev_notes/expert_parallel/backends/nccl_vs_nvshmem.md`
- `dev_notes/expert_parallel/nvshmem/symmetric_buffer_lifetime_leases.md`

## Short Answer

There are two backends in the code:

```text
OLMo-owned symmetric memory
  OLMO_USE_OWN_SYMM_MEM=1  # default
  olmo_core.kernels.olmo_symm_mem
  custom NVSHMEM bootstrap/allocation wrapper
  used by the rowwise EP no-sync path

Torch symmetric memory
  OLMO_USE_OWN_SYMM_MEM=0
  torch.distributed._symmetric_memory
  PyTorch private symmetric-memory API
  used as the fallback backend and by legacy all_to_all_vdev
```

The current production direction for rowwise EP no-sync is OLMo-owned symmetric
memory. The Torch path is still important as a fallback and for the legacy 1D
no-sync `torch.ops.symm_mem.all_to_all_vdev` path.

## Where The Choice Happens

Main code paths:

- `OLMo-core/src/olmo_core/kernels/olmo_symm_mem.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/block.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/ep_no_sync_buffers.py`
- `OLMo-core/src/olmo_core/nn/moe/v2/comm.py`

`olmo_symm_mem.is_enabled()` reads:

```text
OLMO_USE_OWN_SYMM_MEM
```

and defaults to enabled.

Allocation in `ep_no_sync_buffers.py` follows this split:

```text
if olmo_symm_mem.is_enabled():
    tensor = olmo_symm_mem.empty(..., group=ep_pg)
    olmo_symm_mem.rendezvous(tensor, group=ep_pg)
else:
    tensor = torch.distributed._symmetric_memory.empty(...)
    torch.distributed._symmetric_memory.rendezvous(tensor, group=ep_pg)
```

When EP no-sync is enabled, `block.py` also enforces that OLMo-owned symmetric
memory is only used with the rowwise no-sync path. If
`OLMO_USE_OWN_SYMM_MEM=1` and `ep_no_sync_use_rowwise_all_to_all=False`, the code
raises and tells the user to set `OLMO_USE_OWN_SYMM_MEM=0` for the legacy
`torch.ops.symm_mem.all_to_all_vdev` path.

## OLMo-Owned Backend

The OLMo-owned backend is a thin Python wrapper plus custom C++/CUDA/NVSHMEM
extension:

```text
olmo_symm_mem.register_group(group)
  -> gather NVSHMEM unique IDs through torch distributed
  -> ext.olmo_symm_init(...)
  -> ext.olmo_symm_register_group(...)

olmo_symm_mem.empty(shape, dtype, device, group)
  -> ext.olmo_symm_empty(...)
```

The extension then backs rowwise kernels such as:

```text
rowwise_dispatch_put(...)
rowwise_combine_get(...)
rowwise_dispatch_put_scaled(...)
rowwise_combine_get_scaled(...)
```

Current assumptions:

- The first registered group becomes the NVSHMEM bootstrap world.
- Later registered groups must be subsets of that bootstrap world.
- Registered groups are currently rank maps, not full cached NVSHMEM teams.
- Rowwise kernels still use `NVSHMEM_TEAM_WORLD` for stream barriers and
  collective launches.
- Therefore the current safe shape is: bootstrap world equals the EP group that
  enters rowwise EP collectives.

Why we use it:

- It gives OLMo direct control over custom rowwise put/get kernels.
- It supports rowwise FP8 q/scale payloads and OLMo-owned lifetime leases.
- It avoids depending on private PyTorch symmetric-memory internals for the
  rowwise path.
- It lets the CUDA/NVSHMEM kernels own the exact routing, scaling, combine, and
  TBO ordering behavior.

Limits:

- One NVSHMEM bootstrap world per process.
- Not currently a general multi-team symmetric-memory runtime.
- `olmo_symm_mem.barrier(group)` only supports the bootstrap-world group.
- Not suitable for the legacy 1D `all_to_all_vdev` path.
- Expanding it to PP or overlapping EP/PP NVSHMEM domains would require the
  future team/arena design described in the bootstrap-world note.

## Torch Symmetric-Memory Backend

The Torch backend uses the private PyTorch module:

```python
torch.distributed._symmetric_memory
```

The MoE block setup does roughly:

```text
ensure backend is NVSHMEM
  -> _symmetric_memory.get_backend(device)
  -> _symmetric_memory.is_nvshmem_available()
  -> _symmetric_memory.set_backend("NVSHMEM")

register EP process group
  -> _SymmetricMemory.set_group_info(...)
  -> _symmetric_memory.empty(...)
  -> _symmetric_memory.rendezvous(..., group=ep_pg)
```

There is also a group-0 alias path:

```text
OLMO_EP_NO_SYNC_ALIAS_GROUP0=1  # default
```

The reason is that NVSHMEM-backed `symm_mem.empty()` bootstraps through group
`"0"` before the later tensor rendezvous sees the EP process group. The code
therefore tries to alias the EP group metadata as group `"0"` before the first
symmetric allocation.

Historical Torch 2.10 -> 2.11 root cause:

- Torch 2.10 did not have a public subgroup-scoped
  `symm_mem.empty(group=...)` allocation API. The NVSHMEM allocator rejected an
  allocation group name, then initialized NVSHMEM through Python
  `get_group_info("0")`.
- Old OLMo code aliased SymmMem group `"0"` to the EP process group before
  allocation. With torch 2.10, `empty()` therefore initialized NVSHMEM over the
  EP subgroup, so an EP/PP stage whose four ranks entered allocation did not
  wait for the other PP stage.
- Torch commit `31fadcbabe43256c31cfe6ed666e58daa6ab3085`
  (`[SymmMem] Deprecate enable_symm_mem_for_group`, 2026-01-10) changed the
  NVSHMEM allocator to resolve group `"0"` in C++ with
  `resolve_process_group("0")`. That bypassed OLMo's Python
  `_SymmetricMemory.set_group_info("0", ...)` alias, so group `"0"` became the
  real global c10d process group.
- Torch commit `989c482488356da1ba10f4bfd8f6411836a7cece`
  (`[SymmMem] Back symm_mem.empty() with implicit pool`, 2026-01-12) added the
  implicit CUDA mempool path. `TORCH_SYMMMEM_IMPLICIT_POOL=0` can change when
  backend allocation happens, but it does not make Torch SymmMem allocation
  subgroup-scoped.
- Observed old-result split: old OLMo commit
  `42a4484b66ab5f3428802d861e71c21e7a57a6ca` ran with torch `2.10.0+cu128`,
  but hung in a torch 2.11-era environment. That points to runtime SymmMem
  group resolution, not only to the later OLMo refactor.
- Source checks: compare
  `torch/csrc/distributed/c10d/symm_mem/NVSHMEMSymmetricMemory.cu` at
  `v2.10.0` and `v2.11.0` in `/workspace/ref/pytorch`; inspect
  `torch/distributed/_symmetric_memory/__init__.py` at `989c4824883`; inspect
  old OLMo commit `42a4484b66ab5f3428802d861e71c21e7a57a6ca` in
  `/workspace/OLMo-core`.

Why it still matters:

- It backs the legacy no-sync 1D path through `torch.ops.symm_mem.all_to_all_vdev`.
- It is a useful comparison backend for source-memory experiments.
- It can allocate NVSHMEM-backed tensors that work as cross-node IBGDA PUT
  sources, as shown in the IBGDA note.

Limits:

- It is a private PyTorch API.
- It has fragile group-registration and group-0 bootstrap assumptions.
- It does not give OLMo the same direct control over rowwise kernels and buffer
  contracts.
- It is not the preferred rowwise EP backend when the OLMo-owned path is
  available.

## Backend Matrix

| Use case | OLMo-owned symmetric memory | Torch symmetric memory |
| --- | --- | --- |
| Rowwise EP no-sync BF16 | Preferred | Fallback/comparison |
| Rowwise EP no-sync FP8 | Preferred/current path | Not the preferred path |
| Rowwise TBO | Preferred/current path | Not the preferred path |
| Legacy no-sync 1D `all_to_all_vdev` | Not supported | Required |
| Cross-node IBGDA PUT source | Works | Works with NVSHMEM backend |
| Normal PyTorch CUDA source for cross-node IBGDA PUT | Not applicable | Not sufficient |
| Long-term EP + PP one-sided transport | Needs redesign | Not currently enough |

## Operational Guidance

Default for current rowwise EP work:

```bash
OLMO_USE_OWN_SYMM_MEM=1
```

Use the Torch backend only when testing the legacy 1D no-sync path or comparing
against PyTorch symmetric-memory behavior:

```bash
OLMO_USE_OWN_SYMM_MEM=0
torch.distributed._symmetric_memory.set_backend("NVSHMEM")
```

Do not mix the two in one mental model. They can both produce NVSHMEM-visible
memory, but they differ in bootstrap, group registration, supported operations,
and how much control OLMo has over CUDA/NVSHMEM behavior.

## What Was Previously Documented

Before this note, the difference was only documented indirectly:

- The bootstrap-world note explained OLMo-owned NVSHMEM world/team assumptions.
- The IBGDA note showed that both OLMo-owned and Torch NVSHMEM symmetric
  allocations work as cross-node PUT sources.
- The forward-path and buffer-lifetime notes described the rowwise path without
  giving a focused backend comparison.

This note is the canonical short comparison.
