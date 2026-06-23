# One-Sided Pipeline P2P Design

Last updated: 2026-06-19

## Purpose

Pipeline-parallel activation and gradient traffic is currently selectable through
a small backend knob. The stable default is still two-sided NCCL P2P through
`torch.distributed`, while the one-sided NCCL RMA backends are opt-in
prototypes for reducing receiver-side rendezvous interference.

The current backend choices are:

```text
p2p_backend="nccl"          existing two-sided dist.P2POp send/recv path
p2p_backend="nccl_rma"      NCCL PutSignal/WaitSignal with a bounded slot ring
p2p_backend="nccl_rma_ack"  NCCL PutSignal/WaitSignal with one data lane and
                            separate receiver-free ack communicators
p2p_backend="nccl_device"   reserved for a future NCCL device API / GIN backend
```

The code keeps `nccl` as the compatibility path. Images without a usable NCCL
2.29+ header and runtime should continue to use `p2p_backend="nccl"`.

## Problem Shape

The custom PP executor moves two payload types between adjacent virtual stages:

```python
("F", src_stage, dst_stage, microbatch)  # forward activations
("B", src_stage, dst_stage, microbatch)  # backward gradients
```

Those logical keys are the transport contract. The schedule decides when a
stage computes, when a send can launch, and when a receive must be available.
The P2P backend only decides how bytes and readiness signals move.

The old two-sided NCCL path requires both peers to participate in a matching
operation:

```text
sender:   ncclSend(...)
receiver: ncclRecv(...)
```

If one peer reaches the P2P point early, NCCL can launch a resident
`ncclDevKernel_SendRecv` waiting for the other side. CTA caps can reduce the
kernel footprint, but they do not remove the rendezvous. The one-sided RMA path
changes that dependency:

```text
producer:
  copy payload into a registered send slot
  put payload into the receiver's registered data slot
  signal readiness

consumer:
  wait for readiness only when the logical key is needed
  copy the registered data slot into a normal CUDA tensor
  consume that normal tensor in forward/backward
```

This does not make communication free. If the consumer arrives before the data,
it still waits. The intended improvement is that the producer can make progress
without the receiver posting an early receive, and the receiver's wait is placed
at the latest logical consume point.

## Current Code Boundaries

The implementation is intentionally narrow:

- The default `nccl` backend remains the production-safe path.
- The RMA transport is used by the custom PP schedule/stage path.
- Local same-rank stage boundaries bypass remote transport and use direct local
  handoff.
- The RMA transport assumes one common dense PP payload shape/dtype for the
  step, inferred from stage metadata.
- The current payload target is the usual dense hidden-state tensor:

  ```text
  (micro_batch_size, sequence_length, d_model), bf16
  ```

The main code paths are:

```text
src/olmo_core/distributed/parallel/pipeline_parallel.py
src/olmo_core/train/train_module/transformer/pipeline/pipeline_schedule.py
src/olmo_core/train/train_module/transformer/pipeline/pipeline_stage.py
src/olmo_core/train/train_module/transformer/pipeline/p2p_transport.py
src/olmo_core/kernels/nccl_rma_p2p.py
src/olmo_core/kernels/cuda/nccl_rma_p2p.cpp
```

## Backend Behavior

### `nccl`

This is the existing two-sided backend:

```python
dist.batch_isend_irecv([... dist.P2POp(...) ...])
```

It supports the existing PP process group path and the optional dedicated P2P
process group. The CTA knobs are only valid for this backend:

```text
p2p_nccl_min_ctas
p2p_nccl_max_ctas
```

### `nccl_rma`

This backend uses one OLMo-managed NCCL RMA communicator for the PP/P2P group.
Each rank allocates one registered NCCL data window containing the send/receive
staging slots for all logical forward and backward channels.

The slot count is:

```text
num_slots = num_channels * slot_depth
num_channels = 2 * (num_virtual_stages - 1)
```

The `2` is forward plus backward. The `(num_virtual_stages - 1)` term is the
number of adjacent PP edges. There is intentionally no `num_microbatches`
factor.

For a key:

```python
("F" or "B", src_stage, dst_stage, mb)
```

the transport maps to:

```text
direction     = 0 for F, 1 for B
edge_index    = min(src_stage, dst_stage)
channel_index = direction * (num_virtual_stages - 1) + edge_index
slot_lane     = mb % slot_depth
slot_index    = channel_index * slot_depth + slot_lane
```

The bounded-ring contract is that `slot_depth` is large enough for the schedule
overlap window. For `CustomScheduleInterleaved1F1B`, the code currently uses:

```text
max_p2p_overlap_steps = 1
default slot_depth    = max_p2p_overlap_steps + 1 = 2
```

That gives a ping-pong lane per logical channel:

```text
mb0 uses lane 0
mb1 can use lane 1 while mb0 is still outstanding
mb2 can reuse lane 0 after the overlap cap forces older P2P to be reaped
```

For schedules with no bounded overlap cap, `nccl_rma` requires an explicit:

```text
OLMO_NCCL_RMA_P2P_SLOT_DEPTH=<positive integer>
```

### `nccl_rma_ack`

This backend uses the same data path as `nccl_rma`, but forces:

```text
slot_depth = 1
```

Both sender and receiver data staging use one lane per logical channel. Safe
receiver-side reuse comes from a receiver-free ack:

```text
sender:
  if this channel has sent before:
    wait for ack from receiver on this channel's ack communicator
  copy payload into local registered data slot 0
  ncclPutSignal(payload, peer data slot 0) on the data communicator

receiver:
  ncclWaitSignal(data ready) on the data communicator
  copy peer-written data slot 0 into a normal CUDA tensor
  ncclSignal(peer) on this channel's ack communicator
```

The first send on a channel does not wait for an ack because no previous
receiver-side use exists. Every later send waits before reusing the destination
slot.

For `N` virtual stages with `N >= 2`, `nccl_rma_ack` creates:

```text
data communicators: 1
ack communicators:  2 * (N - 1)
```

The ack communicators are created by all ranks in the same deterministic channel
order. They are full PP/P2P-group communicators in the current implementation,
not pair-only communicators.

For the 4-virtual-stage debug setup:

```text
edges:             0-1, 1-2, 2-3
logical channels:  3 forward + 3 backward = 6
RMA contexts:      1 data + 6 ack = 7
data slots/rank:   6
```

`OLMO_NCCL_RMA_P2P_SLOT_DEPTH` must be unset or `1` for this backend.

## Why The Ack Uses Separate Communicators

NCCL 2.29 exposes `sigIdx` and `ctx` fields, but the local NCCL 2.29.7 runtime
rejects nonzero values:

```text
Signal index 1 is invalid (must be 0)
Context 1 is invalid (must be 0)
```

So the practical signal namespace is:

```text
sigIdx = 0
ctx    = 0
```

For data readiness, the transport uses:

```text
opCnt = 1
```

and relies on the schedule preserving per-peer send/wait order for logical data
keys.

For receiver-free acks, a shared signal queue would be ambiguous. If forward
edge `0-1` and backward edge `2-3` shared one ack signal stream, the sender
could consume an ack for the wrong destination slot. There are two GPU-side
ways to avoid that:

```text
1. separate ack communicator per logical channel
2. tagged ack mailbox on a shared ack communicator
```

The implemented backend uses option 1. It is the simplest correctness model:
an ack wait on one communicator cannot consume another channel's ack. The cost
is more NCCL communicators.

The tagged mailbox design remains a possible optimization if communicator count
or startup cost becomes a measured problem. It would need records like:

```text
(channel_id, sequence)
```

plus pending-credit bookkeeping on the sender. That extra protocol logic is not
needed for the current prototype.

## Registered Buffer Model

NCCL RMA requires registered buffers. In local testing, the source buffer also
had to be in a valid NCCL registered window; using a regular PyTorch CUDA tensor
as the `ncclPutSignal()` source failed.

The current transport therefore stages both sides through a registered NCCL
window:

```text
sender regular tensor
  -> copy into local registered slot
  -> ncclPutSignal into peer registered slot
  -> sender slot can be reused after the local send work completes

receiver registered slot
  -> ncclWaitSignal
  -> copy into normal CUDA output tensor
  -> stage stores the normal tensor in received_activations/received_grads
```

The copy-out on receive is deliberate. Forward activations can stay live until
the matching backward finishes. If the registered receive slot itself became
the model input, slot reuse would be tied to activation lifetime and the RMA
window would grow with the number of live microbatches. Instead, the registered
slot is a short-lived staging buffer.

## Destination Buffer Requirement

Yes, the destination side requires preallocated memory. The receiver owns the
registered data window that the sender writes into. The sender addresses the
peer's slot by registered window id plus byte offset.

The receiver does not need to pre-post a matching receive operation. It only
needs the registered window to exist and remain alive. It waits for data
readiness later, when the logical key is actually needed by forward/backward.

In `nccl_rma_ack`, the receiver additionally sends an ack after the copy-out.
That ack means "the destination data slot for this channel is free to be
overwritten", not merely "the sender's local source slot is free."

## Schedule Integration

The schedule stores outstanding P2P work by logical key:

```python
pending_p2p[key].append((handle, op, op_kind, launch_overlap_step))
```

Before a local action consumes a remote input, the schedule waits the exact key:

```python
wait_p2p_key(("F", prev_stage, stage, mb))
wait_p2p_key(("B", next_stage, stage, mb))
```

That exact-key wait discipline is the important correctness boundary. It keeps
the RMA transport aligned with the two-sided backend and avoids timing-based
assumptions.

The code also keeps same-rank virtual-stage boundaries local:

```text
forward local boundary:  set_local_forward_input(...)
backward local boundary: set_local_backward_grad(...)
```

No remote RMA or NCCL P2P is launched for those boundaries.

### Receiver Launch Timing For RMA

The receiver-side timing rule is intentionally different from the two-sided
NCCL P2P rule.

For two-sided `nccl` P2P, posting the receiver early can launch a rendezvous
kernel that waits for the peer and occupies GPU resources. Interleaved 1F1B can
therefore delay receiver-side work until closer to consumption, giving P2P about
one local compute chunk of overlap without an early matching recv.

For one-sided RMA, the sender does not need the receiver to post a matching
operation:

```text
sender:
  copy-in -> put-signal

receiver:
  wait-signal -> copy-out -> ack
```

In `nccl_rma_ack`, the receiver copy-out is also the destination-slot credit:

```text
copy-out -> ack -> sender may reuse that channel's destination slot
```

The current implementation intentionally keeps the receiver side just-in-time:

```text
receiver compute stream:
  wait-signal -> copy-out -> ack -> consumer compute
```

The pipeline schedule may create a recv work handle when the peer producer
appears, but `RMARecvWork.wait()` is the point where the GPU work is actually
enqueued. That wait happens from `wait_for_action_inputs(...)`, immediately
before the local forward or backward chunk consumes the tensor.

This keeps copy-out and ack on the compute stream. A separate recv stream can
become a FIFO bottleneck: an older receive such as `2F7-R` can sit ahead of a
more urgent receive such as `0B4-R`, or a receive copy-out can serialize with
the next compute block through an extra stream dependency. Since the consumer
cannot start until this exact copy-out is complete anyway, running it directly
on the compute stream is the simpler dependency model.

Delaying `copy-out -> ack` also delays destination-slot credit in
`nccl_rma_ack`, but this schedule has slack between first use and reuse of the
same logical receive slot. In an order like:

```text
2B5 -> 2F6 -> 0B4 -> 2F7
```

if a backward receive's copy-out/ack is delayed by one compute tick, there is
still another compute chunk before that channel's destination slot is reused.
So slot credit is not the immediate critical path in the common interleaved
1F1B case.

For example, with local compute order:

```text
0F7 -> 2B5 -> 2F6
```

the implemented shape is:

```text
tick 2B5:
  compute stream: 2B5 -> 2F6-R-wait/copy-out/ack
  send stream:           2B5-S-copy-in/put-signal

tick 2F6:
  compute stream: 2F6
```

The next-input prefetch is opportunistic: it only waits/copies a recv whose
work handle is already pending from an earlier schedule tick. It does not create
and wait a same-tick recv before launching the current send. That avoids warmup
cycles such as both ranks waiting for each other's same-tick forward recv before
either side has launched its forward send.

This is different from:

```text
send stream:    2B5-S-copy-in/put-signal
recv stream:    2F6-R-copy-out, 0B4-R-copy-out, 2F7-R-copy-out
compute stream: 2B5 -> wait for copied-out 2F6 input -> 2F6
```

The more aggressive future design is still an eager, nonblocking recv enqueue:
post `wait-signal/copy-out/ack` when the producer appears, but without blocking
the host and without letting unrelated recv FIFO order delay the next consumer.
The current Python/C++ wrapper does not yet provide that safe eager shape. A
naive eager call to `ncclWaitSignal` can block the host before the peer has
posted the corresponding put, and in `nccl_rma_ack` an eager receiver ack can
also form a cycle with the sender's next ack wait.

Because NCCL 2.29.7 exposes only one usable signal stream per peer
(`sigIdx=0`, `ctx=0`), receiver waits must preserve the per-peer FIFO order of
the sender's puts. With the just-in-time receiver path, this FIFO order is
naturally tied to the consumer order. The overlap-budget cleanup must not force
old RMA recv handles to wait early; otherwise it can copy out a later receive
before an unrelated next compute chunk.

## Overlap Depth

`slot_depth` is the number of data lanes per logical `(direction, edge)`
channel. It is not the number of microbatches and should not scale with
`num_microbatches`.

Depth depends on how many sends for the same logical channel can be outstanding
before the schedule forces older communication to be waited or reaped.

Examples:

```text
depth = 1
  Safe when the sender has a receiver-free ack, or when the schedule guarantees
  no next send can reuse the same channel before the receiver slot is free.

depth = 2
  Safe for a schedule that allows one compute step of P2P overlap. mb0 can use
  lane 0, mb1 can use lane 1, and the schedule must reap mb0 before mb2 reuses
  lane 0.

depth > 2
  Needed only if a schedule deliberately allows more than one same-channel P2P
  operation to stay outstanding before reuse. For example,
  max_p2p_overlap_steps=3 implies a bounded-ring depth of 4.
```

The current bounded-ring `nccl_rma` path computes the default depth from the
schedule overlap cap. The ack path avoids this sizing problem by using one data
lane plus an explicit receiver-free credit.

## Why NCCL RMA Instead Of NVSHMEM PP

OLMo already uses NVSHMEM-style symmetric memory for expert-parallel rowwise
traffic, but that does not make NVSHMEM the best PP transport in the EP+PP
target.

The practical problem is bootstrap and allocation scope:

- The current OLMo symmetric backend has one bootstrap universe per process.
- EP and PP groups are usually different and orthogonal.
- `nvshmem_malloc()` is collective over the bootstrap universe, not a lazy
  subgroup allocation.
- Making PP and EP share one symmetric world would require a global allocation
  plan or arena allocator.

NCCL RMA is a cleaner fit for this PP experiment:

- NCCL already supports many communicators per process.
- RMA communicators can coexist with the existing EP symmetric-memory path.
- Registered windows are scoped to NCCL communicators.
- The receiver does not need to post a matching `Recv`.

NVSHMEM PP remains a research option for PP-only or deliberately unified
EP+PP allocation designs. It is not the active implementation path here.

## Why Not NCCL Device API / GIN First

The NCCL device API / GIN path can express the same one-sided idea, and it may
be useful for environments stuck on NCCL 2.28.x or for future fused kernels.
It is more invasive:

- OLMo would need custom CUDA kernels that call NCCL device APIs.
- Source and destination window lifetime becomes kernel-visible state.
- Wait kernels must still be launched late or they can recreate resident GPU
  waits.

The current implementation uses host-enqueued NCCL RMA APIs instead:

```text
ncclPutSignal(...)
ncclSignal(...)
ncclWaitSignal(...)
ncclCommWindowRegister(...)
```

That keeps the prototype mostly in Python plus a small C++ extension. NCCL
still owns the underlying communication kernels.

## Environment Requirements

The RMA backends require NCCL 2.29+ headers and runtime. The extension loader
must not accidentally pick up an older system NCCL install.

The current workspace image is suitable:

```text
torch:              2.12.0+cu130
torch CUDA:         13.0
torch helper NCCL:  (2, 29, 7)
RMA header:         /opt/conda/lib/python3.12/site-packages/nvidia/nccl/include
RMA library:        /opt/conda/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2
ncclGetVersion():   22907
```

There is still an older `/usr` NCCL install in this image. The RMA extension
must compile and link against the Python package NCCL path above, not `/usr`.

See the versioning note for the exact loader details:

```text
/workspace/dev_notes/pipeline_parallel/p2p/nccl_versioning_for_rma_extension.md
```

## Functional Validation

Focused unit/smoke coverage that has passed in this image:

```bash
PYTHONPATH=src pytest -q \
  src/test/train/train_module/transformer/pipeline_rma_transport_test.py \
  src/test/kernels/nccl_rma_p2p_test.py \
  src/test/train/train_module/transformer/config_test.py

PYTHONPATH=src OLMO_NCCL_RMA_EXT_VERBOSE=1 \
  torchrun --standalone --nproc_per_node=2 \
  src/test/train/train_module/transformer/pipeline_rma_ack_transport_smoke.py

PYTHONPATH=src OLMO_RMA_SCHEDULE_SMOKE_BACKEND=nccl_rma_ack \
  torchrun --standalone --nproc_per_node=2 \
  src/test/train/train_module/transformer/pipeline_rma_schedule_smoke.py

PYTHONPATH=src torchrun --standalone --nproc_per_node=2 \
  src/test/train/train_module/transformer/pipeline_rma_transport_smoke.py

PYTHONPATH=src torchrun --standalone --nproc_per_node=2 \
  src/test/train/train_module/transformer/pipeline_rma_schedule_smoke.py
```

The smaller s002-derived debug train also passed end to end with the ack backend:

```bash
PYTHONPATH=src OLMO_RMA_DEBUG_MAX_STEPS=1 \
  OLMO_PP_DRY_RUN_MODE=reduced_true_pp \
  OLMO_PP_DRY_RUN_MICROBATCHES=2 \
  torchrun --standalone --nproc_per_node=8 \
  src/scripts/train/OLMoE3-dev-260614-s002-rma-debug.py \
  train rma-debug-rma-ack ai2/jupiter
```

That run used:

```text
world size:          8 GPUs
PP:                  2
EP:                  2
MoE folded mesh:     pp=2, ep_dp=2, ep_mp=2
layers:              8
virtual PP stages:   4
split points:        [2, 4, 6]
d_model / d_attn:    512 / 512
sequence length:     512
rowwise EP A2A:      enabled
```

It completed the reduced true-PP dry run and one real training step with:

```text
optim/step skipped: 0
train/CE loss:      11.54
```

## Current Limitations

The RMA backends are functional prototypes, not yet the final performance
answer.

Known limitations:

### 2026-06-20: Inter-node Host RMA Is Not Supported

The RMA path was reproduced outside the full training stack with a minimal
2-node, 1-rank-per-node transport smoke:

```bash
bash /workspace/beaker-toolbox/run_script_remotely.sh \
  /workspace/hostfile2 \
  /workspace/tmp/olmo_rma_2node_smoke.sh
```

That launcher ran:

```bash
PYTHONPATH=src NCCL_DEBUG=WARN OLMO_NCCL_RMA_P2P_DEBUG=1 \
  torchrun \
  --rdzv_endpoint <node0>:10087 \
  --rdzv_id olmo-rma-smoke-<timestamp> \
  --rdzv_backend static \
  --nnodes 2 \
  --nproc-per-node 1 \
  --node_rank <0-or-1> \
  src/test/train/train_module/transformer/pipeline_rma_ack_transport_smoke.py
```

The first host-enqueued one-sided RMA operation failed before any pipeline
schedule logic was involved. Rank 0 failed in `ncclPutSignal`, rank 1 failed in
`ncclWaitSignal`, and NCCL printed:

```text
NCCL WARN One sided RMA: host RMA is not supported in this communicator.
ncclPutSignal(...): invalid argument
ncclWaitSignal(...): invalid argument
```

Conclusion: the current NCCL 2.29.7 host-enqueued RMA API path is usable for the
tested single-node communicator, but not for the tested inter-node communicator.
This is a communicator/NCCL capability limit, not a pipeline schedule ordering
bug. The failure reproduces with the direct transport smoke before `OLMoE3`
training, PP scheduling, or the backend executor has a chance to matter.

The implementation now treats `nccl_rma` and `nccl_rma_ack` as single-node PP
transports:

- Direct construction of `NCCLRMAPipelineP2PTransport` on a multi-node group
  fails fast with a clear message listing the hostnames in the group.
- The schedule-level P2P backend executor detects a multi-host P2P group and
  falls back from `nccl_rma` / `nccl_rma_ack` to the regular two-sided `nccl`
  backend.
- A 2-node schedule smoke with `OLMO_RMA_SCHEDULE_SMOKE_BACKEND=nccl_rma_ack`
  passed by taking this fallback path and printing the warning.

This means an inter-node training command may still set:

```bash
OLMO_RMA_DEBUG_P2P_BACKEND=nccl_rma_ack
```

but if the PP/P2P group spans multiple hosts, the actual transport will be
regular `nccl`. RMA profiling remains a single-node experiment unless we switch
to a supported NCCL device/GIN-style RMA path or another inter-node one-sided
transport.

- The transport uses registered staging slots and therefore adds a copy on send
  and a copy on receive.
- The registered data window is allocated for every rank in the PP/P2P group,
  even though a rank only uses the adjacent edges it participates in.
- The ack mode creates one full-group NCCL communicator per logical channel.
- The payload inference assumes one common dense 3D bf16 PP payload shape for
  the step.
- Performance has not yet been validated under the full target s002 shape.

## Next Decisions

The implementation is ready for functional comparison. The next decisions should
be driven by profiling:

1. Compare `nccl`, `nccl_rma`, and `nccl_rma_ack` under the real PP+EP overlap
   window.
2. Check whether the added staging copies erase the benefit of removing the
   two-sided rendezvous.
3. Measure ack communicator startup/runtime overhead.
4. If communicator count is a problem, evaluate the tagged ack mailbox.
5. If staging copies dominate, evaluate producing PP payloads directly into
   registered memory or fusing the copy with producer/consumer work.
