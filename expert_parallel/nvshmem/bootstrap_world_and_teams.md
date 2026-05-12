# NVSHMEM Bootstrap World And Teams

Date: 2026-05-05

## Short Definition

In NVSHMEM, "bootstrap" is the process that brings a set of processes into one
NVSHMEM job. During bootstrap, ranks exchange the information NVSHMEM needs to
assign PE IDs, initialize transports, and make symmetric heap allocations
meaningful across the participating processes.

After bootstrap, `NVSHMEM_TEAM_WORLD` means the full set of PEs that joined that
NVSHMEM job. It does not necessarily mean `torch.distributed.group.WORLD`.

In OLMo-core's OLMo-owned symmetric-memory path, the first process group passed
to `olmo_symm_mem.init()` or `olmo_symm_mem.register_group()` becomes the
NVSHMEM bootstrap world.

One rank/process should be modeled as belonging to one NVSHMEM bootstrap world.
The rank can then belong to many NVSHMEM teams inside that world. This differs
from NCCL, where the same process can naturally hold many independent process
groups/communicators with different memberships.

## Current OLMo-Owned Setup

Relevant files:

- `/workspace/OLMo-core/src/olmo_core/kernels/olmo_symm_mem.py`
- `/workspace/OLMo-core/src/olmo_core/kernels/cuda/symm_mem_vdev2d_kernel.cu`
- `/workspace/OLMo-core/src/olmo_core/nn/moe/v2/block.py`

The Python setup path is:

```python
olmo_symm_mem.register_group(group)
  -> init(group)
     -> all_gather NVSHMEM unique IDs across group
     -> ext.olmo_symm_init(unique_ids, rank_in_group, group_size, device)
     -> _BOOTSTRAP_GLOBAL_RANKS = global ranks in group
  -> build rank_to_pe mapping for group
  -> ext.olmo_symm_register_group(group_name, rank_to_pe)
```

The first initialized group is remembered as `_BOOTSTRAP_GLOBAL_RANKS`. A later
attempt to initialize OLMo-owned NVSHMEM with a different rank set is rejected:

```text
OLMo symmetric memory is already initialized for ranks ..., cannot reinitialize
for ranks ...
```

At the C++ level, `olmo_symm_init()` calls:

```cpp
nvshmemx_set_attr_uniqueid_args(rank, world_size, ids.data(), &attr);
nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);
```

That creates one NVSHMEM job per process, with one `NVSHMEM_TEAM_WORLD`.

Example:

```text
64 GPUs
EP_MP size = 4
```

Today, because OLMo-owned NVSHMEM is initialized from `self.ep_pg`, the global
training job effectively contains 16 independent 4-PE NVSHMEM bootstrap worlds.
From the point of view of any one rank, there is still only one NVSHMEM world:
its EP group. Therefore `NVSHMEM_TEAM_WORLD` in the rowwise EP kernels is a
4-PE world barrier/collective domain, not a 64-PE one.

## Current "Group" Representation

For OLMo-owned rowwise kernels, registered groups are not true NVSHMEM teams
today. They are stored as:

```cpp
struct OlmoSymmGroupInfo {
  int world_size = 0;
  int* rank_to_pe_dev = nullptr;
};
```

`rank_to_pe_dev` maps logical rank-in-group to PE-in-bootstrap-world. The
rowwise kernels then do:

```cpp
nvshmem_team_t team = NVSHMEM_TEAM_WORLD;
rank_to_pe_dev = olmo_group->rank_to_pe_dev;
group_size = olmo_group->world_size;
```

So the data movement can route logical group ranks to bootstrap-world PEs, but
the stream barriers and collective launches still use `NVSHMEM_TEAM_WORLD`.

This is okay only when the bootstrap world is exactly the participating group
for the operation. For today's EP rowwise path, that is the intended shape:

```python
olmo_symm_mem.register_group(self.ep_pg, ...)
```

Therefore `NVSHMEM_TEAM_WORLD` effectively means "the EP group" in current
OLMo-owned rowwise EP training.

## Current Barrier API

The Python-level barrier we exposed is intentionally world-only:

```python
olmo_core.kernels.symm_mem_vdev2d.nvshmem_world_barrier()
olmo_core.kernels.olmo_symm_mem.barrier(group)
```

The low-level function enqueues:

```cpp
nvshmemx_barrier_on_stream(NVSHMEM_TEAM_WORLD, stream)
```

The high-level `olmo_symm_mem.barrier(group)` validates that `group` is exactly
the bootstrap rank set before calling the world barrier. It refuses inner
subgroups because current code does not create/caches true NVSHMEM teams for
those subgroups.

## Assumptions In The Current Code

The current OLMo-owned path assumes:

1. There is one NVSHMEM bootstrap world per process.
2. The first OLMo-owned symmetric-memory group is the bootstrap world.
3. Later registered groups must be subsets of that bootstrap world.
4. Rowwise EP kernels use `NVSHMEM_TEAM_WORLD`, plus a rank map, instead of a
   true per-group `nvshmem_team_t`.
5. Stream barriers in rowwise put/get are world-team barriers.
6. Collective rowwise launches are world-team collective launches.

This is fine when only EP uses OLMo-owned NVSHMEM and the bootstrap world is the
EP group.

## Allocation Semantics

NVSHMEM teams do not create team-local symmetric heaps. `nvshmem_malloc`,
`nvshmem_free`, and related symmetric heap allocation calls are collective over
all PEs in the NVSHMEM job, i.e. the bootstrap world. They are not scoped to an
arbitrary `nvshmem_team_t`.

This means:

```text
one 64-PE NVSHMEM world
  -> nvshmem_malloc(size) must be called by all 64 PEs with the same size
```

It is not valid for each EP or PP team to call `nvshmem_malloc()` with its own
buffer count or size:

```text
EP team 0 calls malloc(size_a)
EP team 1 calls malloc(size_b)
PP team 0 calls malloc(size_c)
```

That is not a team-scoped allocation protocol. It would violate the symmetric
heap allocation rules.

If a future one-world design is used, OLMo needs a logical allocator above
NVSHMEM:

```text
global symmetric arena allocated identically by all PEs
  -> OLMo suballocator assigns logical slices to EP/PP buffers
  -> per-rank/per-team metadata decides which slices are actually used
```

This supports different logical buffer layouts, but it cannot remove all
reserved-memory slack when ranks have different peak symmetric-memory needs.
For example, with `PP=2` and 7 layers, stage 0 may own 4 layers while stage 1
owns 3 layers. In a single NVSHMEM world, raw per-layer `nvshmem_malloc()` calls
cannot happen 4 times on stage 0 and 3 times on stage 1. All PEs must execute
the same allocation sequence. A global arena can avoid fake logical layer
allocations, but the physical arena still needs enough capacity for the maximum
per-PE requirement, unless the unused space is reused for other live buffers.

### Dummy Padding In Older Allocation Paths

Some OLMo code still has a dummy symmetric-allocation padding path. Its purpose
is allocation-sequence alignment, not useful model storage: if all PEs share one
NVSHMEM world, a PP stage with fewer MoE blocks may need to perform placeholder
allocations so it keeps up with a stage that owns more MoE blocks.

The current zero-waste direction should prefer smaller bootstrap worlds,
team-aware logical planning, or a global arena/suballocator over relying on
dummy per-block allocations. Treat padding as historical compatibility unless a
specific bootstrap mode proves it is still required.

## What Happens If PP Also Wants NVSHMEM

If future pipeline parallel (PP) p2p wants NVSHMEM and PP uses a different rank
set from EP, the current setup is not enough.

Case 1: PP ranks are outside the EP bootstrap group.

This does not work with the current setup. Those PP peers are not NVSHMEM PEs in
this process's NVSHMEM job, and OLMo-owned NVSHMEM refuses reinitializing with a
new rank set.

Case 2: We bootstrap over a larger group, such as full distributed world.

This can make both EP and PP peers addressable, but the current rowwise EP
kernels would still use `NVSHMEM_TEAM_WORLD`. That means EP rowwise barriers and
collective launches would involve the full bootstrap world, not only the EP
group. At best this adds unnecessary synchronization. At worst it can hang if
only EP ranks enter a rowwise operation while non-EP ranks in the bootstrap
world do not.

Case 3: PP p2p uses only direct put/get and no subgroup collectives.

This might be possible if the PP peers are already inside the bootstrap world
and the code only needs global PE routing plus explicit point-to-point signals.
But as soon as PP needs a team-scoped barrier, ordering collective, or clean
group-level API, it needs a real PP NVSHMEM team.

## Connected-Component Rule

The useful mental model is:

```text
NVSHMEM bootstrap world = connected component of ranks that need one-sided
                          NVSHMEM addressability with each other
NVSHMEM team            = subgroup inside that world used for collectives,
                          barriers, and ordering
```

If a rank participates in both EP and PP NVSHMEM communication, those EP and PP
domains cannot be modeled as two independent overlapping NVSHMEM worlds. The
rank has one bootstrap world, and both communication domains must become teams
inside that world.

Example:

```text
64 GPUs
PP = 2
EP_MP = 8
EP_DP = 8
total DDP = 32
```

It is tempting to propose:

```text
EP world for PP stage 0: 32 PEs
EP world for PP stage 1: 32 PEs
PP world:                64 PEs
```

This does not work, because every rank would need to belong to both an EP
NVSHMEM world and the 64-PE PP NVSHMEM world. That is an overlapping-world
model, not a team model.

If PP uses NVSHMEM across the two pipeline stages, the PP edges connect the two
stage-local EP worlds into one addressability component. The smallest valid
NVSHMEM world is therefore the connected component of the union of EP and PP
NVSHMEM edges. In the simplified example above, if PP connects all ranks across
the two stages, that component may be all 64 PEs.

If the model has an independent data-parallel axis and the union of EP and PP
edges does not cross that axis, then the smallest worlds can be smaller than the
global training world. For example, if each DP replica has independent EP and PP
traffic, an NVSHMEM world per DP replica may be sufficient. The rule is not
"always one 64-PE world"; the rule is "one world per connected NVSHMEM
communication component, with no rank in two worlds."

Inside each such world, create real teams for the actual synchronization
domains:

```text
world component
  -> EP_MP teams
  -> PP teams or PP-edge teams/metadata
  -> future teams as needed
```

This minimizes allocation scope compared with blindly bootstrapping over the
entire training world, but it still does not provide team-local allocation.

## Future Direction

To support EP and PP NVSHMEM together cleanly, OLMo-owned symmetric memory
should move toward real team support:

1. Bootstrap NVSHMEM over each connected component of ranks that may communicate
   through OLMo-owned NVSHMEM. This may be full distributed world, but it may
   also be smaller, such as one component per independent DP replica.
2. Create and cache `nvshmem_team_t` handles per torch process group.
3. Extend `OlmoSymmGroupInfo` to store the team handle, not only
   `rank_to_pe_dev`.
4. Use the EP team for rowwise EP kernels.
5. Use the PP team for future pipeline p2p barriers or team-scoped operations.
6. Keep `rank_to_pe_dev` only where kernels need logical rank to global PE
   routing, or replace it with team-relative rank translation when possible.
7. Change `olmo_symm_mem.barrier(group)` from world-only validation to a real
   team barrier once subgroup teams exist.
8. Replace direct per-buffer `nvshmem_malloc()` usage with a component-level
   symmetric allocation plan or arena when multiple NVSHMEM teams with different
   logical buffer needs share the same bootstrap world.

The resulting model would be:

```text
NVSHMEM bootstrap world = addressability universe
NVSHMEM teams           = synchronization/collective domains
OLMo group_name         = lookup key for the right team and rank mapping
```

That separates addressability from synchronization, which is the main missing
piece in the current EP-only implementation.

## Zero-Waste Implication

With one NVSHMEM world, literal zero reserved symmetric-memory waste is possible
only if all PEs in that world have identical peak symmetric-memory requirements,
or if all otherwise-unused capacity is reused by other live buffers. If ranks in
the same bootstrap world inherently need different amounts of symmetric memory,
some reserved slack is unavoidable.

Therefore, the practical optimization target is:

```text
smallest valid bootstrap worlds
+ real teams inside each world
+ lifetime-aware OLMo suballocation
```

not "one process can join overlapping worlds" and not "teams have independent
heaps."
