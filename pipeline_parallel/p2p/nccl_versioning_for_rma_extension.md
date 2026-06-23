# NCCL Versioning For RMA Extension

Date: 2026-05-05

## Why This Matters

The PP one-sided P2P plan depends on NCCL 2.29 APIs:

```text
ncclPutSignal(...)
ncclSignal(...)
ncclWaitSignal(...)
ncclCommWindowRegister(...)
```

The current torch environment was built with NCCL 2.28.9, but the Python
environment can install a newer `nvidia-nccl-cu12` runtime package. This creates
three different "NCCL version" concepts that should not be confused:

```text
1. Torch compiled-against NCCL version
2. Python package metadata version for nvidia-nccl-cu12
3. Actual libnccl.so runtime version loaded into the process
```

For building and running an OLMo C++ extension that calls NCCL 2.29 RMA APIs,
the actual loaded runtime library and the headers used at extension build time
matter most.

## Current Baseline Before Upgrade

Before the package swap:

```text
torch:              2.11.0+cu128
torch CUDA:         12.8
torch NCCL helper:  (2, 28, 9)
nvidia-nccl-cu12:   2.28.9
```

Torch metadata pins:

```text
nvidia-nccl-cu12==2.28.9; platform_system == "Linux"
```

The NCCL package location is:

```text
/opt/conda/lib/python3.12/site-packages/nvidia/nccl/
```

with:

```text
include/nccl.h
lib/libnccl.so.2
```

## One-Time Container Upgrade Experiment

In a disposable container, we installed:

```bash
python -m pip install --upgrade --no-deps nvidia-nccl-cu12==2.29.7
```

After that:

```text
python package metadata: nvidia-nccl-cu12 2.29.7
torch.cuda.nccl.version(): still reports (2, 28, 9)
```

This looks surprising, but in this environment `torch.cuda.nccl.version()`
appears to report the NCCL version torch was compiled against, not necessarily
the dynamically loaded `libnccl.so` runtime version after the pip package swap.

## Runtime Library Check

The reliable runtime check is `ncclGetVersion()` from the loaded library:

```bash
python - <<'PY'
import ctypes

lib = ctypes.CDLL(
    "/opt/conda/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2"
)
v = ctypes.c_int()
rc = lib.ncclGetVersion(ctypes.byref(v))
print("rc", rc)
print("version", v.value)
PY
```

Observed after the upgrade:

```text
version 22907
```

The process maps also showed that Python/Torch loaded:

```text
/opt/conda/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2
```

and `nm` showed the required symbols are present:

```text
ncclCommWindowRegister
ncclPutSignal
ncclSignal
ncclWaitSignal
```

So the package swap did install and load an NCCL 2.29.7 runtime, even though the
torch helper still reported `(2, 28, 9)`.

## What To Use For The Extension

Build the OLMo RMA extension against the installed NCCL package:

```text
headers:
  /opt/conda/lib/python3.12/site-packages/nvidia/nccl/include/nccl.h

library:
  /opt/conda/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2
```

The extension should:

1. Include the NCCL header from the `nvidia-nccl-cu12` package.
2. Link against the matching `libnccl.so.2` from the same package.
3. At module initialization or first RMA use, call `ncclGetVersion()`.
4. Refuse to enable RMA if runtime version is less than `22900`.
5. Check symbol availability at build time with `#if NCCL_VERSION_CODE >= 22900`
   or equivalent guards if the header provides the needed version macro.

Do not intentionally load a second NCCL runtime from somewhere else. Torch and
the OLMo extension should resolve to the same `libnccl.so.2` in the process.

## Registered Source And Destination Buffers

The first local `ncclPutSignal()` smoke test found that the source buffer must
also be in a valid NCCL registered window. Using a regular PyTorch CUDA tensor
as `localbuff` failed with:

```text
ncclPutSignal: srcWinHost is not in a valid symmetric window
```

Using an `ncclMemAlloc()` buffer registered with `ncclCommWindowRegister()` as
the source succeeded.

This is documented indirectly:

- the `ncclPutSignal()` API page explicitly says the target `peerWin` must be
  registered
- the broader NCCL user-buffer/window-registration docs say source and
  destination buffers must be registered for registered-buffer NCCL operations
- the window-registration examples allocate and register both `src` and `dst`

Implication for PP: registered receive slots are not enough. The first practical
implementation should also provide registered send slots, then copy or produce
the stage output/gradient into those send slots before calling
`ncclPutSignal()`.

## Signal Index And Context Limits In 2.29.7

The 2.29.7 header exposes `sigIdx` and `ctx` in:

```text
ncclPutSignal(..., int sigIdx, int ctx, ...)
ncclWaitSignalDesc_t{opCnt, peer, sigIdx, ctx}
```

but the runtime tested locally rejected nonzero values:

```text
Signal index 1 is invalid (must be 0)
Context 1 is invalid (must be 0)
```

So for this prototype, do not assume that `sigIdx` or `ctx` can distinguish
multiple logical transfers. The usable signal namespace is effectively:

```text
sigIdx = 0
ctx    = 0
```

The PP RMA transport uses `opCnt=1` for each logical receive and relies on a
consistent per-peer FIFO ordering between puts and waits.

The one-lane ack transport uses the same constraint in the reverse direction:
receiver-free acks are sent with `ncclSignal(peer, sigIdx=0, ctx=0)` on
separate ack communicators, one communicator per logical PP `(direction, edge)`
channel. That lets a sender wait for the correct channel's destination-slot
credit before reusing data slot 0, without needing `sigIdx` or `ctx` as tags.

## What This Means For Training Without Code Changes

For a one-time-use container, it is reasonable to run existing training after
upgrading the NCCL pip package to 2.29.7. It tests whether torch built against
2.28.9 can operate with the newer runtime in this environment.

This is still an unsupported package override:

```text
torch requires nvidia-nccl-cu12==2.28.9
installed nvidia-nccl-cu12==2.29.7
```

but it is a useful disposable-container experiment.

Minimum checks before a full run:

```bash
python - <<'PY'
import torch, importlib.metadata as md, ctypes

print("torch", torch.__version__)
print("torch helper nccl", torch.cuda.nccl.version())
print("package", md.version("nvidia-nccl-cu12"))

lib = ctypes.CDLL(
    "/opt/conda/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2"
)
v = ctypes.c_int()
lib.ncclGetVersion(ctypes.byref(v))
print("runtime nccl", v.value)
PY
```

Expected after the upgrade:

```text
torch helper nccl (2, 28, 9)
package 2.29.7
runtime nccl 22907
```

Then run a short distributed smoke test or a very short training job. Watch for:

- NCCL init failures
- NCCL version mismatch errors across ranks/nodes
- communicator creation failures
- collective or P2P hangs

All ranks in a distributed job should use the same `nvidia-nccl-cu12` package and
load the same NCCL runtime version.

## Clean Production Answer

The clean production answer is not a pip-package override. It is a PyTorch /
container build whose declared and tested NCCL dependency is already at least
2.29.

The pip override is useful for:

- validating that existing torch training does not immediately break
- prototyping an OLMo RMA extension in a disposable container
- confirming the NCCL 2.29 symbols and headers are usable

It should not be treated as the final deployment story without further
qualification.

## Related Notes

- PP P2P design:
  `/workspace/dev_notes/pipeline_parallel/p2p/one_sided_pipeline_p2p_design.md`
- EP backend decision:
  `/workspace/dev_notes/expert_parallel/backends/nccl_vs_nvshmem.md`

## 2026-06-19 Current Env Status

The current workspace image is in good shape for the NCCL RMA prototype:

```text
torch:              2.12.0+cu130
torch CUDA:         13.0
torch helper NCCL:  (2, 29, 7)
RMA header:         /opt/conda/lib/python3.12/site-packages/nvidia/nccl/include
RMA library:        /opt/conda/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2
ncclGetVersion():   22907
```

There is still an older system NCCL install under `/usr`:

```text
/usr/include/nccl.h: NCCL_VERSION_CODE 22803
```

That older header/runtime does not expose `ncclPutSignal` / `ncclSignal` /
`ncclWaitSignal`, so the RMA extension must not accidentally compile or link
against `/usr`. The OLMo RMA loader now searches explicit NCCL installs,
requires `NCCL_VERSION_CODE >= 22900`, prefers the Python package NCCL path,
and links the exact versioned soname when only `libnccl.so.2` is present:

```text
-I/opt/conda/lib/python3.12/site-packages/nvidia/nccl/include
-L/opt/conda/lib/python3.12/site-packages/nvidia/nccl/lib
-l:libnccl.so.2
-Wl,-rpath,/opt/conda/lib/python3.12/site-packages/nvidia/nccl/lib
```

This matters because some env images may still be Torch 2.11 / CUDA 12.8 with
NCCL 2.28.x. Those images should keep using the existing `p2p_backend="nccl"`
path unless they provide a matching NCCL 2.29+ header and runtime through
`NCCL_HOME` or `NCCL_INCLUDE_DIR` plus `NCCL_LIB_DIR`.

Smoke commands that passed in this image:

```bash
PYTHONPATH=src pytest -q \
  src/test/kernels/nccl_rma_p2p_test.py \
  src/test/train/train_module/transformer/pipeline_rma_transport_test.py \
  src/test/train/train_module/transformer/config_test.py

PYTHONPATH=src OLMO_NCCL_RMA_EXT_VERBOSE=1 \
  torchrun --standalone --nproc_per_node=2 \
  src/test/kernels/nccl_rma_p2p_smoke.py

PYTHONPATH=src torchrun --standalone --nproc_per_node=2 \
  src/test/train/train_module/transformer/pipeline_rma_transport_smoke.py

PYTHONPATH=src torchrun --standalone --nproc_per_node=2 \
  src/test/train/train_module/transformer/pipeline_rma_schedule_smoke.py

PYTHONPATH=src OLMO_NCCL_RMA_EXT_VERBOSE=1 \
  torchrun --standalone --nproc_per_node=2 \
  src/test/train/train_module/transformer/pipeline_rma_ack_transport_smoke.py

PYTHONPATH=src OLMO_RMA_SCHEDULE_SMOKE_BACKEND=nccl_rma_ack \
  torchrun --standalone --nproc_per_node=2 \
  src/test/train/train_module/transformer/pipeline_rma_schedule_smoke.py

PYTHONPATH=src OLMO_RMA_DEBUG_P2P_BACKEND=nccl_rma_ack \
  OLMO_RMA_DEBUG_MAX_STEPS=1 \
  OLMO_PP_DRY_RUN_MODE=reduced_true_pp \
  OLMO_PP_DRY_RUN_MICROBATCHES=2 \
  torchrun --standalone --nproc_per_node=8 \
  src/scripts/train/OLMoE3-dev-260614-s002-rma-debug.py \
  train rma-debug-rma-ack ai2/jupiter
```

One caveat: do not use `OLMO_NCCL_RMA_EXT_FORCE_REBUILD=1` with the raw
two-rank smoke as currently written. Rank 0 loads/rebuilds the extension before
the broadcast while rank 1 is already waiting in `broadcast_object_list()`, so
the extension loader's distributed rebuild barrier can deadlock. Normal cached
loads and first-time non-forced builds work for the tested smokes.

## 2026-06-20 Inter-node Host RMA Check

A 2-node, 1-rank-per-node smoke on `holmes-cs-aus-555` and
`holmes-cs-aus-556` showed that the NCCL 2.29.7 host-enqueued one-sided RMA
APIs are not supported for that inter-node communicator. The direct transport
smoke failed with NCCL's own warning:

```text
NCCL WARN One sided RMA: host RMA is not supported in this communicator.
ncclPutSignal(...): invalid argument
ncclWaitSignal(...): invalid argument
```

The same code path passes on a single node. Therefore version availability
(`ncclGetVersion() == 22907` and symbols present) is necessary but not sufficient
for this prototype: the communicator also has to support host-enqueued RMA. In
the tested environment, that means the RMA PP backends are single-node only.

The pipeline backend executor now falls back to `p2p_backend="nccl"` when a
requested RMA backend sees multiple hostnames in the P2P group. Direct transport
construction still fails fast for multi-node groups so low-level tests do not
mask the unsupported NCCL capability.
