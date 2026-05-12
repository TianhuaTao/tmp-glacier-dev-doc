# One-Sided Pipeline P2P Design

Date: 2026-05-05

## Motivation

OLMo-core currently uses NCCL P2P for pipeline-parallel activation and gradient
traffic. In the custom pipeline executor, each schedule tick builds logical P2P
transfers and launches them through:

```python
dist.batch_isend_irecv([... dist.P2POp(...) ...])
```

This works correctly now for both:

- `CustomScheduleInterleaved1F1B`
- `CustomSchedule1F1BV`

but profiling shows an important performance problem. `ncclDevKernel_SendRecv`
can stay resident while waiting for the peer rank to reach the matching P2P.
Even with CTA caps, the kernel can still interfere with overlapped transformer
compute through SM occupancy, memory bandwidth, L2/cache pressure, and link
traffic. The CTA cap changes the NCCL grid, but does not make overlapped P2P
free.

The pipeline schedule is static and known globally. That gives us more
structure than generic point-to-point communication:

- all stage-to-stage edges are known
- all microbatch transfer keys are known
- producer and consumer times are known symbolically
- activation/gradient lifetimes are computable
- buffer reuse can be planned

This suggests replacing two-sided NCCL P2P with a one-sided transport:

```text
preallocate receive buffers
producer writes directly into peer's buffer
producer signals readiness
consumer waits on readiness and consumes local receive tensor
receiver marks slot reusable after the tensor lifetime ends
```

The original candidate was an OLMo-owned NVSHMEM/symmetric-memory transport.
After reviewing NVSHMEM bootstrap and allocation semantics, NCCL one-sided P2P
(`ncclPutSignal` / `ncclWaitSignal`) is now the preferred candidate for the
EP+PP MoE target because it preserves NCCL's communicator model while avoiding
two-sided send/recv rendezvous.

The goal is not merely to reduce nominal P2P latency. The main goal is to avoid
long peer-rendezvous `SendRecv` kernels sitting on the GPU during useful compute.

## Rendezvous Problem

The current two-sided NCCL P2P path requires both peers to participate in a
matching operation:

```text
sender:
  ncclSend(...)

receiver:
  ncclRecv(...)
```

If one side reaches the P2P point before the other side, the earlier side can
launch a GPU-side NCCL kernel that waits for the peer. That waiting period is
the rendezvous problem: the communication kernel is resident before useful data
movement can complete, and it can interfere with overlapped transformer compute.

The one-sided design changes the dependency:

```text
sender at producer tick s:
  wait for local payload readiness
  put payload into receiver's pre-registered slot
  signal readiness

receiver at consumer tick s+1 or later:
  wait for the readiness signal only immediately before compute consumes data
  use local receive slot
```

This does not eliminate waiting in the mathematical sense. If the receiver
reaches the consume point before the signal arrives, it must still wait. The
intended win is that the sender can start the remote write as soon as the payload
is ready, without requiring the receiver to pre-post a matching receive, and the
receiver can delay its wait until the last responsible moment. In the common
case, by the time the receiver reaches the wait, the signal has already arrived
or is close, so the resident waiting window is much shorter.

This reasoning applies to both NCCL 2.29 host-side one-sided P2P and NCCL
2.28.9 device-side GIN. The distinction between them is implementation
complexity and control surface, not the fundamental dependency graph.

## Goal

Build a pipeline P2P transport that can be selected for both custom pipeline
schedules:

```text
custom_interleaved_1F1B
custom_1F1B_V
```

The transport should be independent of the symbolic schedule family. The shared
executor `_step_microbatches()` already sees the same logical transfer keys for
both schedules:

```python
("F", src_stage, dst_stage, microbatch)
("B", src_stage, dst_stage, microbatch)
```

The one-sided transport should plug in at that logical-key layer, so the
schedule continues to decide *what* runs and *when*, while the transport decides
*how* the activation/gradient payload moves.

Success criteria:

1. Correctness matches NCCL P2P for forward activations and backward gradients.
2. Works for both custom interleaved 1F1B and 1F1B-V.
3. Preserves local same-rank handoff behavior; no remote transport traffic for
   local V middle boundaries.
4. Avoids NaN/inf-gradient issues by retaining exact logical-key waits.
5. Reduces profiler bubbles or compute slowdown caused by resident NCCL P2P.
6. Has a clean fallback to NCCL P2P.

## Current Pipeline P2P Shape

`CustomPipelineStage` currently has four P2P methods:

```python
get_fwd_send_ops(mb)
get_fwd_recv_ops(mb)
get_bwd_send_ops(mb)
get_bwd_recv_ops(mb)
```

They allocate or retrieve tensors and return `dist.P2POp` objects. The shared
schedule executor then groups and launches those ops.

Forward activation:

```text
stage s forward produces stage_output
if s+1 is remote:
  sender sends fwd_cache[mb][1]
  receiver stores recv buffer in received_activations[mb]
  receiver later calls _retrieve_recv_activations(mb)
```

Backward gradient:

```text
stage s backward produces grad wrt stage input
if s-1 is remote:
  sender sends bwd_cache.pop(mb)
  receiver stores recv buffer in received_grads[mb]
  receiver later calls _retrieve_recv_grads(mb)
```

Important lifetime difference:

- A forward activation receive buffer is not consumed only by the immediate
  forward. It becomes the stage input and is stored in `fwd_cache` until that
  microbatch's backward finishes.
- A backward gradient receive buffer is consumed by the backward pass and can be
  released after that backward has used it.

The existing code already tracks outstanding P2P by logical key. That is the
right abstraction to preserve.

## Proposed Architecture

Introduce a transport abstraction below the schedule executor:

```python
class PipelineP2PTransport:
    def prepare_step(...): ...
    def enqueue_send(key, op_kind, tensor, src_stage, dst_stage, mb): ...
    def enqueue_recv(key, op_kind, dst_stage, src_stage, mb, meta): ...
    def wait_key(key): ...
    def wait_ops(op_kinds): ...
    def prune_completed(): ...
    def finish_step(): ...
```

Implement transport backends:

```text
NCCLTwoSidedPipelineP2PTransport  # wraps current dist.P2POp behavior
NCCLRMAPipelineP2PTransport       # NCCL one-sided PutSignal/WaitSignal
NCCLDevicePipelineP2PTransport    # NCCL device-initiated/GPU-initiated networking
SymmMemPipelineP2PTransport       # OLMo-owned NVSHMEM transport, prototype/research
```

The first implementation can be less abstract internally, but the schedule
executor should stop directly constructing `dist.P2POp` lists once an alternate
transport path exists. The key design point is that all transports expose the same
logical waits:

```python
wait_key(("F", src_stage, dst_stage, mb))
wait_key(("B", src_stage, dst_stage, mb))
```

This is what made the current V schedule correct after the earlier ordering and
coalesced-handle bugs. Do not regress to timing-based waits.

## P2P Backend Summary

The pipeline P2P problem should be treated as a transport selection problem, not
as "replace NCCL with NVSHMEM everywhere".

```text
Backend                  Status for EP+PP zero-waste target
-----------------------  ------------------------------------------------------
two-sided NCCL P2P       Current baseline; correct, but SendRecv kernels can
                         sit resident while waiting for peers.

NVSHMEM symmetric P2P    Not viable as the primary EP+PP target if we require
                         zero reserved-memory waste and keep current EP
                         NVSHMEM. It has one bootstrap world per process, and
                         nvshmem_malloc is world-collective rather than
                         team-local. Keep only for PP-only/no-EP prototypes or
                         research.

NCCL one-sided P2P       Preferred candidate when NCCL >= 2.29 is available.
                         Uses host-enqueued ncclPutSignal/ncclWaitSignal on
                         registered NCCL windows. Preserves NCCL's many-
                         communicator model and avoids receiver-posted Recv.

NCCL device-initiated    Viable fallback/research candidate with NCCL 2.28.7+
communication / GIN      for cross-node GPU-initiated networking. More invasive
                         because OLMo must write CUDA kernels that use NCCL's
                         device API and manage registered windows/source slots.
```

The near-term architecture should keep two-sided NCCL as the stable default,
prototype NCCL one-sided P2P first once the NCCL stack is new enough, and use
NCCL device-initiated communication only if the 2.29 host-side RMA path is not
available soon or if fusing communication into custom CUDA kernels becomes a
clear win.

Important: NCCL 2.29 RMA and NCCL GIN should be evaluated under the same
scheduling discipline:

```text
send as early as the producer data is ready
wait as late as the consumer can safely wait
```

Neither backend is automatically free of resident waits. Both can still block
the GPU if the receiver wait is launched too early or if the producer is late.
Their shared advantage over two-sided `SendRecv` is that receiver participation
is not required for the sender to make progress.

## Prototype Status In OLMo-Core

The first NCCL 2.29 RMA prototype is wired into the custom loop-style PP
executor behind:

```python
PipelineParallelConfig(p2p_backend="nccl_rma")
```

The backend is intentionally opt-in. The default remains:

```python
PipelineParallelConfig(p2p_backend="nccl")
```

The config also reserves a future backend name:

```python
PipelineParallelConfig(p2p_backend="nccl_device")
```

but this errors today because the NCCL device API / GIN path is not implemented.

Current implementation shape:

- OLMo creates its own NCCL communicator for the PP group.
- Each rank allocates one registered NCCL window for all forward and backward
  PP payload slots in a step.
- Each send copies the activation/gradient into the rank's registered send slot,
  then calls `ncclPutSignal()` to write into the peer's same-offset slot.
- Each receive exposes the registered window slot as the activation/gradient
  tensor and calls `ncclWaitSignal()` only when the schedule waits for the
  logical P2P key.
- The prototype currently supports the custom loop/interleaved schedule path.

Two local smoke tests passed on 2 GPUs:

```bash
torchrun --standalone --nproc_per_node=2 \
  src/test/train/train_module/transformer/pipeline_rma_transport_smoke.py

torchrun --standalone --nproc_per_node=2 \
  src/test/train/train_module/transformer/pipeline_rma_schedule_smoke.py
```

## NCCL Signal Semantics Observed Locally

NCCL 2.29.7 exposes `sigIdx` and `ctx` fields in the one-sided P2P API, but the
runtime tested here rejects nonzero values:

```text
Signal index 1 is invalid (must be 0)
Context 1 is invalid (must be 0)
```

So the practical signal model in this environment is one FIFO signal queue per
peer, not one independent signal stream per PP slot.

This also means `opCnt` should be used as "wait for N more signals from this
peer queue", not as a cumulative per-peer operation counter. An early prototype
used cumulative counts and deadlocked because one wait could consume a later
signal for a different logical PP key.

The current PP RMA transport therefore uses:

```text
sigIdx = 0
ctx    = 0
opCnt  = 1
```

for each logical receive. Correctness depends on keeping the per-peer order of
sender `PutSignal` operations and receiver `WaitSignal(opCnt=1)` operations
consistent. The existing schedule-level logical key ordering gives us this for
the tested loop/interleaved smoke case, but this is an important constraint to
re-check before enabling additional schedules such as 1F1B-V.

## Receive Buffer Model

For each remote stage boundary and direction, allocate receive slots on the
consumer rank.

Forward edge:

```text
src stage s -> dst stage s+1
payload shape: dst.inputs_meta
lifetime: F_recv(s+1, mb) through B_cont(s+1, mb)
```

Backward edge:

```text
src stage s -> dst stage s-1
payload shape: dst.outputs_meta
lifetime: B_recv(s-1, mb) through B(s-1, mb)
```

Current MoE pipeline P2P payloads are normally:

```text
(micro_batch_size, sequence_length, d_model), dtype=bf16
```

but the implementation should use the existing stage metadata rather than
hard-coding shape or dtype.

### Slot Assignment

We know the full schedule, so we can precompute a slot index for every transfer:

```python
slot = slot_for(key)
key = ("F" or "B", src_stage, dst_stage, mb)
```

The simple first version can allocate one slot per live transfer key. A better
version computes interval coloring per edge/direction:

```text
interval start = producer tick
interval end   = last consumer tick
slots for an edge = chromatic number of overlapping intervals
```

For forward activation receives, the interval must extend until the stage
backward continuation frees the activation. For backward gradient receives, the
interval can end after the consuming backward has launched/finished on the
compute stream.

The schedule text already reports peak live activations by rank. A similar
counter should report:

```text
symm_p2p_slots_by_edge
symm_p2p_bytes_by_rank
symm_p2p_total_bytes
```

### Tensor Ownership

The receive slot is allocated on the consumer rank. From PyTorch's point of view
it should still be a normal `torch.Tensor`.

For the NCCL 2.29 RMA prototype, both the destination and source pointers need
to live in valid NCCL registered windows. A first smoke test with a regular
PyTorch CUDA tensor as the source failed with:

```text
ncclPutSignal: srcWinHost is not in a valid symmetric window
```

This is documented somewhat indirectly. The `ncclPutSignal()` API page clearly
says the target `peerWin` must be a registered window, but does not emphasize
the source-side requirement in the same place. The broader NCCL user-buffer and
window-registration documentation says source and destination buffers must be
registered for registered-buffer NCCL operations, and its window-registration
examples allocate and register both `src` and `dst` windows.

So the PP transport cannot assume that a regular local stage output or gradient
tensor can be used directly as `localbuff` for `ncclPutSignal()`. The practical
choices are:

```text
1. copy regular stage output/gradient into a registered send slot, then put
2. arrange for producer kernels to write directly into registered send slots
3. use a compatible allocator so stage outputs are born in registerable windows
```

The first prototype should use registered send slots because it is the least
invasive. Later versions can decide whether the extra copy is acceptable or
whether producer outputs should be allocated/fused into NCCL-registered memory.

This makes put/signal the natural first implementation:

```text
sender:
  wait until remote slot is free for this epoch
  copy or produce payload into local registered send slot
  put registered send slot into remote_recv_slot
  signal remote_ready[slot] = epoch

receiver before compute:
  wait until local_ready[slot] == epoch
  return local symmetric tensor as received_activations[mb] or received_grads[mb]
```

A `get` variant is possible for transports that support it, but it has the same
basic source-memory issue in reverse: the producer payload must be remotely
readable or copied into a registered send slot first. Start with put/signal.

## Preferred Direction: NCCL One-Sided P2P

NCCL 2.29 added one-sided P2P RMA operations:

```text
ncclPutSignal(...)
ncclSignal(...)
ncclWaitSignal(...)
```

The key property is that `ncclPutSignal()` writes into a peer's registered
window and updates a remote signal without requiring the target rank to post a
matching receive operation. The target rank only needs to enqueue
`ncclWaitSignal()` before consuming the data.

This matches the desired pipeline P2P protocol:

```text
producer:
  wait for local compute event
  ncclPutSignal(local_tensor, peer, peer_recv_window, slot_offset)

consumer:
  before forward/backward consumes the key:
    ncclWaitSignal(peer)
    use local recv slot
```

Advantages over OLMo-owned NVSHMEM for the final MoE EP+PP target:

- NCCL already supports many communicators/process groups per process.
- PP one-sided communicators can coexist with the current EP-owned NVSHMEM
  worlds.
- There is no "one rank in two NVSHMEM worlds" conflict.
- There is no global NVSHMEM symmetric heap allocation requirement.
- Registration is scoped to the NCCL communicator. For PP, that can be a PP
  group or even a small edge/pair communicator.
- The receiver does not need to post an early `ncclRecv`, avoiding the most
  obvious `ncclDevKernel_SendRecv` residency problem.

Important caveats:

- The target memory must be registered with `ncclCommWindowRegister()`.
- `ncclCommWindowRegister()` is collective over the communicator, and size is
  equal by default. This is still much easier to control than a global NVSHMEM
  world because the communicator can be PP-local or edge-local.
- NCCL documentation currently says `sigIdx` and `ctx` must be `0`, so slot
  readiness should be modeled with monotonically increasing signal counts per
  peer/context rather than arbitrary per-slot signal IDs.
- The API is not exposed by `torch.distributed` today. It likely requires a
  small C++ extension and either private access to PyTorch NCCL communicators or
  separate OLMo-managed NCCL RMA communicators.
- This means OLMo needs host-side extension code, but not an OLMo-owned CUDA
  communication kernel. The extension would call NCCL host APIs such as
  `ncclCommWindowRegister()`, `ncclPutSignal()`, and `ncclWaitSignal()`; NCCL
  still supplies the GPU kernels that perform the communication.
- This still uses NCCL for network progress. It may not remove all GPU-side
  communication residency, but it should remove the two-sided rendezvous where
  the receiver posts early and waits in `ncclRecv`.
- `ncclWaitSignal()` can still become a resident wait if it is enqueued too
  early. The transport should enqueue waits at exact logical consume points,
  not pre-post them merely to mirror the old receive calls.
- NCCL one-sided P2P is documented as available since NCCL 2.29. The current
  checked environment reports NCCL 2.28.9, so this requires a newer NCCL stack
  before it can be prototyped directly.

The recommended PP transport order is therefore:

```text
1. Current two-sided NCCL P2P baseline
2. NCCL RMA PutSignal/WaitSignal prototype
3. NCCL device-initiated/GPU-initiated networking prototype if 2.29 RMA is
   blocked or if a fused CUDA-kernel design is needed
4. OLMo-owned NVSHMEM PP prototype only for no-EP or research cases
```

### NCCL RMA Window Shape

Use the same schedule slot planner as the NVSHMEM design, but register receive
slots as NCCL windows:

```text
edge/direction receive slots
  -> one contiguous receive arena per peer/direction, or
  -> one window per slot class if that simplifies offsets
```

Possible communicator choices:

```text
PP group communicator:
  + fewer communicators
  - registration size may need to cover all local PP edges

PP edge/pair communicator:
  + tightest registration size and simplest peer mapping
  + helps with asymmetric stage buffer requirements
  - more communicators/windows to create
```

For the 0-waste goal, edge/pair communicators are attractive: only the two ranks
that use an edge need to participate in that edge's window registration. This
does not conflict with EP NVSHMEM because it is NCCL, not another NVSHMEM world.

### NCCL RMA Implementation Sketch

At schedule/model initialization:

1. Build the PP transfer slot plan.
2. Create OLMo-managed NCCL RMA communicators for PP groups or edges.
3. Allocate local receive-slot tensors. Prefer `ncclMemAlloc()` or a compatible
   VMM allocator if required by `ncclCommWindowRegister()`.
4. Register receive windows collectively on each RMA communicator.
5. Record slot offsets and peer ranks.

At runtime:

```text
send key:
  retain source tensor
  copy source tensor to registered send slot, unless source already lives in one
  comm stream waits producer event
  ncclPutSignal(send_slot, count, dtype, peer, recv_window, offset, 0, 0, 0, comm, stream)
  record completion event

recv key:
  ncclWaitSignal(desc(peer, opCnt), comm, stream)
  compute stream waits ready event
  return local recv slot tensor
```

Because `sigIdx`/`ctx` are currently fixed to `0`, each receive dependency should
track the expected signal count from its peer. Same-peer same-context
`ncclPutSignal` operations are ordered, so the schedule can map transfer keys to
monotonic counts per peer/direction.

Important implementation distinction:

```text
NCCL 2.29 RMA:
  OLMo writes host-side C++ extension code.
  OLMo calls NCCL host APIs and enqueues work on CUDA streams.
  NCCL provides the underlying GPU communication kernels.
  OLMo does not write a custom __global__ communication kernel for put/wait.

NCCL 2.28 device API / GIN:
  OLMo writes C++/CUDA extension code.
  OLMo writes custom __global__ kernels.
  Those kernels call NCCL device APIs such as gin.put() / waitSignal().
```

So "PyTorch does not expose the API" means OLMo needs an extension. It does not,
by itself, mean OLMo needs to implement the network put/wait as CUDA kernels.

## NCCL Device-Initiated Communication Option

NCCL 2.28 introduced a device-side communication API, and NCCL 2.28.7 added GIN
(GPU-Initiated Networking) for cross-node networking. GIN is a different
implementation path from NCCL 2.29 one-sided P2P, but it can express the same
important protocol shape for PP: producer-side one-sided put plus receiver-side
late wait.

The high-level shape would be:

```text
host setup:
  create normal ncclComm_t for a PP edge or PP group
  create ncclDevComm from that communicator
  allocate/register communication windows
  pass device communicator/window metadata to CUDA kernels

producer CUDA kernel:
  wait for producer-side readiness if needed
  use NCCL device API / GIN to put bytes into peer registered window
  signal readiness through the device API protocol

consumer CUDA kernel or wait kernel:
  wait for the expected peer signal
  make the receive slot visible to the compute stream
```

This is attractive because it may work with a 2.28.x NCCL stack and may
eventually allow tighter compute/communication fusion. Like NCCL 2.29 RMA, it
can avoid the old requirement that the receiver post a matching `Recv` before
the sender can complete the transfer. It is not as simple as host-enqueued
`ncclPutSignal`:

- OLMo must write and launch custom CUDA kernels that call NCCL device APIs.
- The source side may need to copy into registered send windows unless stage
  outputs are produced directly in registered memory.
- The receive side may need a custom wait kernel. That kernel should be launched
  as late as possible, immediately before the consumer compute needs the payload.
  If launched early, it can recreate the same kind of resident waiting period
  that the design is trying to avoid.
- Window registration, device-communicator lifetime, and GIN context management
  become part of the OLMo extension.
- The implementation is much closer to writing a transport library than calling
  a host-side NCCL primitive.

Comparison with NCCL 2.29 one-sided P2P:

```text
Question                         NCCL 2.29 RMA        NCCL 2.28 device API / GIN
-------------------------------  --------------------  -------------------------
One-sided data movement          yes                   yes, through gin.put()
Avoids receiver-posted Recv      yes                   yes, if scheduled this way
Late receiver wait discipline    required              required
CPU API simplicity               high                  low
PyTorch integration complexity   medium/high           high
OLMo C++ extension required      yes                   yes
OLMo CUDA comm kernel required   no                    yes
Works with NCCL 2.28.9           no                    possibly
Cross-node target                yes                   yes, through GIN
Compute/comm fusion potential    limited               higher
Main risk                        version availability  implementation complexity
```

So the device API is a credible fallback, not the first choice. Prototype it
only after a small proof-of-concept confirms that the local NCCL headers/runtime
support the required GIN APIs and that a late one-CTA put/wait kernel reduces
the actual PP overlap problem.

Primary references:

- NCCL one-sided P2P API:
  https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/p2p.html
- NCCL device-initiated communication:
  https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html

## Synchronization Protocol

The minimum metadata per slot:

```text
ready[slot]      # written by producer, waited by consumer
free[slot]       # written by consumer, waited by producer
epoch[slot]      # monotonically increasing token to avoid stale reuse
```

One possible state machine:

```text
consumer initializes slot free = epoch

producer:
  wait remote free[slot] == epoch if slot reuse can cross steps
  put payload into remote data[slot]
  signal remote ready[slot] = epoch or increment remote signal count

consumer:
  wait local ready[slot] == epoch
  use local data[slot]
  after tensor lifetime ends:
    signal local free[slot] = epoch + 1

next reuse:
  epoch += 1
```

The epoch must include the training step, not just the microbatch id, because
microbatch ids repeat every step.

The protocol needs to be safe across:

- skipped local boundaries
- schedule reset when the number of microbatches changes
- evaluation/forward-only mode
- exceptions or early termination during profiling

For a first prototype, it is acceptable to allocate enough slots to avoid reuse
within a training step, and only use `free` to protect reuse across steps. With
NCCL RMA, the first prototype may omit a remote `free` signal if the slot planner
guarantees no reuse until a known step boundary and the schedule waits for all
outstanding sends before reusing the receive arena.

## Stream Semantics

Correct stream ordering is as important as the one-sided operation itself.

Producer side:

```text
compute stream produces tensor
record event
comm stream waits event
comm stream launches put+signal operation
source tensor must stay alive until comm event completes
```

Consumer side:

```text
comm stream waits ready
record event
compute stream waits event before forward/backward consumes tensor
```

If the producer tensor can be freed or reused by PyTorch before the comm stream
finishes, call `tensor.record_stream(comm_stream)` or retain it in an
outstanding-transfer object until completion.

This matters especially for backward sends. The current NCCL path pops
`bwd_cache[mb]` when building the send op. A one-sided put path must retain that
gradient tensor until the put has completed.

## OLMo Symmetric Backend Integration

This section describes the original NVSHMEM direction. It remains useful for
code reuse and for no-EP/research prototypes, but it is no longer the preferred
EP+PP plan because NCCL RMA can coexist with the existing EP NVSHMEM layout.

OLMo already has an owned symmetric-memory backend:

```python
from olmo_core.kernels import olmo_symm_mem

tensor = olmo_symm_mem.empty(shape, dtype=dtype, device=device, group=group)
olmo_symm_mem.rendezvous(tensor, group=group)
```

and CUDA extension entry points such as:

```text
olmo_symm_get_unique_id()
olmo_symm_init(...)
olmo_symm_empty(...)
olmo_symm_register_group(...)
```

The existing rowwise EP kernels already use NVSHMEM `put`/`get` operations.
Pipeline P2P can reuse the extension/build infrastructure and group metadata
model, but it needs new kernels because pipeline P2P is dense tensor copy plus
slot signaling, not rowwise routing.

Proposed new extension functions:

```text
pipeline_p2p_put_signal(
    src_tensor,
    remote_dst_base,
    ready_flags,
    free_flags,
    slot,
    epoch,
    peer_rank,
    group_name,
    nblocks,
)

pipeline_p2p_wait_ready(
    ready_flags,
    slot,
    epoch,
)

pipeline_p2p_mark_free(
    free_flags,
    slot,
    epoch_next,
    peer_rank or local_only,
)
```

The exact API may change, but keep these operations explicit:

1. copy payload
2. signal payload readiness
3. wait for readiness
4. mark slot reusable

Do not hide synchronization inside Python dictionaries or implicit tensor
destructors.

## Bootstrap Universe Problem

This is the biggest design caveat for the NVSHMEM version of the transport.

The current OLMo symmetric backend has one NVSHMEM bootstrap universe per
process:

```python
_BOOTSTRAP_GLOBAL_RANKS: tuple[int, ...] | None
```

Once initialized for one group, it refuses to initialize for a different group.
That is correct for the current EP no-sync implementation, but pipeline P2P
changes the topology.

In EP+PP:

```text
EP no-sync wants EP-MP groups
pipeline P2P wants PP groups
```

Those groups are usually orthogonal, not nested. A process cannot simply
initialize OLMo symmetric memory for an EP group and later initialize it for a PP
group.

There are three possible approaches.

### Option A: PP-only prototype

First implement NVSHMEM pipeline P2P for runs without OLMo-owned EP symmetric
memory.

Pros:

- smallest prototype
- validates transport mechanics
- works for dense PP or MoE with EP symmetric memory disabled

Cons:

- does not solve the final EP+PP target

### Option B: unified bootstrap group plus planned allocations

Initialize OLMo symmetric memory once over a group that contains all ranks that
may use either EP symmetric memory or pipeline P2P. In practice this may be a
full world/dense mesh group for the training run.

Then all symmetric allocations must be planned and called collectively over that
bootstrap universe, or served from a preallocated symmetric arena.

Pros:

- one NVSHMEM world
- EP subgroups and PP subgroups can both be registered as mappings inside that
  world
- likely the right long-term direction if NVSHMEM only allows one world per
  process

Cons:

- existing `olmo_symm_mem.empty(group=ep_group)` is not enough. If only the EP
  subgroup calls `nvshmem_malloc()` while the bootstrap group is world-sized, it
  can deadlock.
- requires prewarming/planning all symmetric allocations, or adding an arena
  allocator where the collective allocation happens once and subgroup users
  carve local views from it.

### Option C: multiple independent NVSHMEM worlds

Extend the backend to support multiple independent bootstrap universes per
process.

Pros:

- EP and PP could remain independent

Cons:

- likely not supported or not simple with NVSHMEM process initialization
- much higher implementation risk
- should not be assumed without a proof-of-concept

Updated recommendation:

1. Do not use OLMo-owned NVSHMEM for PP in the EP+PP zero-waste target.
2. Keep current EP rowwise NVSHMEM worlds exactly as they are.
3. Use NCCL RMA PutSignal/WaitSignal for PP if the NCCL stack is new enough.
4. If NCCL 2.29 RMA is blocked, evaluate NCCL device API / GIN before falling
   back to NVSHMEM PP.
5. Treat OLMo-owned NVSHMEM PP as a PP-only/no-EP prototype or research path.
6. Treat multiple independent NVSHMEM worlds per process as unsupported unless
   proven by a separate proof-of-concept.

## Allocation Plan for NVSHMEM Option B

To make a unified bootstrap safe, avoid lazy subgroup allocations inside the PP
schedule.

At model/schedule initialization:

1. Build the PP schedule table.
2. Compute all pipeline P2P receive slot requirements.
3. Compute EP no-sync symmetric buffer requirements, or force existing EP
   prewarm to participate in the same global allocation plan.
4. Collectively allocate a symmetric arena or a fixed list of symmetric tensors
   across the bootstrap group.
5. Register subgroups:
   - PP line groups for pipeline P2P
   - EP-MP groups for rowwise MoE
6. Hand typed tensor views to the pipeline transport and EP buffers.

This avoids the old failure mode where one PP stage lazily allocates symmetric
memory while another PP stage is waiting in pipeline receive.

## Integration With Existing Schedules

Both custom schedules should use the same transport.

### Interleaved 1F1B

Placement:

```text
rank r owns stages r and r + p
```

Traffic mostly follows the looped virtual-stage order. Any backend sees the
same logical keys:

```text
F: s -> s+1
B: s -> s-1
```

No schedule-specific transport logic should be needed.

### 1F1B-V

Placement:

```text
rank r owns stages r and 2p - 1 - r
```

V has a local middle boundary:

```text
stage p-1 -> stage p
```

on the same physical rank. This already skips NCCL P2P via local handoff and
should continue to skip remote P2P.

The V schedule has more bidirectional exchanges and tight tick-point producer /
consumer edges. One-sided P2P may help by reducing resident NCCL rendezvous
kernels, but it does not remove the schedule-level need for slack/pull-ahead
variants.

## Proposed Runtime Config

Add a transport selection knob under pipeline config:

```python
TransformerPipelineParallelConfig(
    ...,
    p2p_backend="nccl",       # default two-sided NCCL
    # or
    p2p_backend="nccl_rma",   # NCCL one-sided PutSignal/WaitSignal
    # or
    p2p_backend="nccl_device", # NCCL device API / GIN prototype
    # or
    p2p_backend="symm_mem",   # NVSHMEM prototype/research
)
```

Possible detailed knobs:

```python
p2p_nccl_rma_comm_scope="edge"  # "edge" or "pp_group"
p2p_nccl_rma_num_slots="auto"
p2p_nccl_rma_validate=True

p2p_nccl_device_comm_scope="edge"  # "edge" or "pp_group"
p2p_nccl_device_num_slots="auto"
p2p_nccl_device_validate=True

p2p_symm_bootstrap="pp"       # prototype, no EP symmetric memory
p2p_symm_bootstrap="world"    # future unified EP+PP plan
p2p_symm_num_slots="auto"
p2p_symm_nblocks=0            # 0 = kernel default
p2p_symm_validate=True        # compare/debug metadata and slot state
```

Keep existing two-sided NCCL settings available:

```python
p2p_use_separate_group=True
p2p_nccl_min_ctas=1
p2p_nccl_max_ctas=2
```

but they should only apply to the two-sided NCCL backend.

## Correctness Checklist

All nontrivial P2P backends must satisfy:

- Every remote forward receive buffer is ready before `forward_one_chunk()`
  retrieves it.
- Every remote backward gradient buffer is ready before `backward_one_chunk()`
  retrieves it.
- Forward activation buffers remain alive until the corresponding backward
  finishes.
- Backward gradient send tensors remain alive until the remote write/send
  completes.
- Slot reuse cannot expose stale data from a previous microbatch or previous
  training step.
- Local boundaries never use remote transport.
- Resetting the number of microbatches rebuilds or validates the slot plan.
- Forward-only/eval mode does not wait for backward transfers.
- The transport works with both PP schedules without schedule-specific special
  cases.

For NCCL RMA specifically:

- Registered windows are alive until all outstanding puts/waits are complete.
- Signal counts are monotonic and mapped unambiguously to transfer keys.
- Same-peer signal ordering is not broken by launching operations on multiple
  streams or multiple communicators.
- The C++ extension reports a clear error when NCCL is older than 2.29 or lacks
  the RMA symbols.

For NCCL device-initiated communication specifically:

- The extension verifies at build and runtime that the NCCL device API and GIN
  support are present.
- Device communicators, registered windows, and GIN contexts outlive every
  kernel that may use them.
- Any registered send staging buffer is not reused before the device-side put
  has completed.
- Wait kernels are launched at exact logical consume points, so they do not
  become the same kind of long-lived resident work that we are trying to avoid
  with two-sided NCCL SendRecv.

## Debugging and Verification

Start with a debug mode that can run multiple transports:

```text
two-sided NCCL transport output
NCCL RMA transport output
NCCL device-initiated transport output, if enabled
NVSHMEM transport output, if enabled
compare loss and grad norm
```

Useful instrumentation:

- NVTX labels matching existing P2P labels:
  - `6F8-S`
  - `7F8-R`
  - `6B3-S`
  - `5B3-R`
- slot id and epoch in optional verbose NVTX:
  - `6F8-S slot3 e104`
- counters:
  - number of puts
  - number of ready waits
  - signal count by peer
  - number of free waits
  - max wait time by direction
  - slot reuse count
  - bytes sent per edge

Test ladder:

1. Unit-test slot planner on synthetic PP tables.
2. Single-node, no EP, custom interleaved 1F1B, small model.
3. Single-node, no EP, 1F1B-V, small model.
4. Compare outputs/grad norms against NCCL for a deterministic tiny run.
5. Profile PP=4 current MoE shape with current EP NVSHMEM layout intact.
6. If NCCL RMA is unavailable or insufficient, test the NCCL device API / GIN
   prototype before revisiting NVSHMEM PP and the unified bootstrap/allocation
   tradeoff.

## Risks

### NCCL RMA Risks

1. **Version availability.**  
   NCCL one-sided P2P is documented as available since NCCL 2.29. The current
   environment reports NCCL 2.28.9, so this requires a newer NCCL stack.

2. **No PyTorch public wrapper.**  
   `torch.distributed` does not expose `ncclPutSignal`, `ncclWaitSignal`, or
   window registration. We need a C++ extension and probably OLMo-managed NCCL
   communicators. This extension is expected to enqueue NCCL host APIs, not to
   implement a custom CUDA communication kernel.

3. **Window allocation constraints.**  
   NCCL window registration supports `ncclMemAlloc()` and compatible VMM
   allocators. Ordinary PyTorch CUDA tensors may not be directly registerable.
   In the first local prototype, `ncclPutSignal()` also rejected a regular
   PyTorch CUDA source tensor; the source had to be in a valid registered NCCL
   window. This likely means PP needs registered send slots or registered output
   allocation, not only registered receive slots. This requirement is clearer in
   the general user-buffer/window-registration docs than on the `ncclPutSignal`
   API page itself.

4. **Signal model limitations.**  
   Current docs require `sigIdx=0` and `ctx=0`, so key-level readiness must be
   represented through ordered signal counts rather than many independent signal
   variables.

5. **Progress/resource behavior.**  
   One-sided NCCL should avoid receiver-side early `Recv` residency, but it may
   still launch NCCL GPU work for cross-node progress. `ncclWaitSignal()` must
   also be scheduled late; if pre-posted too early, it can still become resident
   waiting. It must be profiled.

### NCCL Device API / GIN Risks

1. **Implementation complexity.**  
   This path requires OLMo CUDA kernels that call NCCL device APIs. That is a
   larger surface than a host-enqueued RMA wrapper.

2. **Source-buffer registration/copy cost.**  
   If GIN requires source data to live in registered memory, stage outputs may
   need to be copied into registered send slots before the remote put. That copy
   can erase the expected overlap win unless it is fused or avoided.

3. **Wait-kernel residency.**  
   A device-side wait can be made small, but it is still GPU work. The same
   late-wait discipline as NCCL 2.29 RMA is required. We need to prove it
   interferes less than current `ncclDevKernel_SendRecv`.

4. **API maturity.**  
   The API is newer and lower-level than normal NCCL collectives. Header/runtime
   compatibility and cross-node behavior must be checked in the actual training
   container.

5. **Debuggability.**  
   Bugs may look like custom CUDA memory-ordering issues, NCCL progress issues,
   or schedule-key lifetime bugs. Start with a tiny deterministic harness.

### NVSHMEM Risks

1. **Bootstrap conflict with EP no-sync.**  
   This is the largest risk. The current OLMo-owned symmetric backend cannot
   initialize EP and PP NVSHMEM worlds independently.

2. **Allocation collectivity.**  
   `nvshmem_malloc()` is collective over the bootstrap universe. Lazy subgroup
   allocation can deadlock unless allocations are globally planned.

3. **Polling overhead.**  
   Replacing NCCL with NVSHMEM does not eliminate GPU-side waiting. Poorly
   designed wait kernels can still occupy SMs.

4. **Memory overhead.**  
   Preallocated receive slots add memory. The schedule planner must report this
   before training.

5. **Stream/lifetime bugs.**  
   Incorrect stream recording or source tensor lifetime can silently corrupt
   activations/gradients.

6. **Inter-node behavior.**  
   NVSHMEM performance and progress behavior may differ between NVLink and
   InfiniBand. Test both.

## Recommended Next Steps

1. Add a pure Python slot planner that consumes `pipeline_order` and emits:
   - transfer keys
   - edge/direction
   - lifetime interval
   - slot id
   - peak slots/bytes by rank

2. Add `PipelineP2PTransport` scaffolding and keep NCCL behavior as the default
   backend.

3. Prototype NCCL RMA PP transport when NCCL >= 2.29 is available:
   - use OLMo-managed NCCL RMA communicator(s)
   - preallocate/register receive slots during schedule initialization
   - use `ncclPutSignal` for forward and backward payloads
   - use `ncclWaitSignal` at exact logical-key waits
   - support both custom interleaved 1F1B and 1F1B-V

4. Validate against NCCL on a tiny deterministic run.

5. Profile against two-sided NCCL on the current PP setup with EP NVSHMEM
   enabled.

6. If NCCL 2.29 RMA is blocked by the container stack, build a minimal NCCL
   device API / GIN proof-of-concept before attempting a full transport.

7. Keep the NVSHMEM PP-only prototype as a fallback/research branch, not the
   primary EP+PP zero-waste plan.

The short version: implement pipeline P2P as a transport backend below the
shared custom schedule executor. For the final MoE EP+PP target, prefer NCCL
one-sided RMA because it gives put/signal semantics without disturbing the
current zero-waste EP NVSHMEM layout. If the NCCL 2.29 requirement is a blocker,
evaluate NCCL device-initiated/GPU-initiated networking as a lower-level 2.28.x
fallback. Use OLMo-owned NVSHMEM for PP only in no-EP or research configurations
unless the symmetric-memory bootstrap and allocation tradeoff is deliberately
accepted.
