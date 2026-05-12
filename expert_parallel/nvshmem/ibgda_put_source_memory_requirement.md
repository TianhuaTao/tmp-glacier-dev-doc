# Rowwise IBGDA PUT Source Memory Requirement

Date: 2026-05-04

## Summary

For the OLMo rowwise EP kernel path using `NVSHMEM_IB_ENABLE_IBGDA=1`, inter-node
`nvshmemx_putmem_warp` does not work reliably when the PUT source is a regular
PyTorch CUDA allocation. The source does not need to be specifically OLMo
symmetric memory, but it does need to be NVSHMEM-backed / NVSHMEM-visible memory.

In practice, both of these work as cross-node PUT sources:

- OLMo-owned symmetric tensors from `olmo_symm_mem.empty(...)`
- Torch symmetric tensors from `torch.distributed._symmetric_memory.empty(...)`
  with backend `NVSHMEM`

Regular `torch.cuda` tensors worked for intra-node routes, but hung for
cross-node routes under IBGDA.

## Repro

Script:

```bash
/workspace/OLMo-core/src/scripts/repro/olmo_symm_ibgda_repro.py
```

Launcher:

```bash
/workspace/beaker-toolbox/node_cmd-repro-olmo-symm-ibgda.sh
```

Run pattern:

```bash
bash /workspace/beaker-toolbox/run_script_remotely.sh \
  /workspace/hostfile2 \
  /workspace/beaker-toolbox/node_cmd-repro-olmo-symm-ibgda.sh \
  "--source-kind <regular|torch|olmo> --rows 8 --dim 128 --iters 1 --nblocks 1"
```

Important environment:

```bash
OLMO_USE_OWN_SYMM_MEM=1
NVSHMEM_IB_ENABLE_IBGDA=1
NVSHMEM_IBGDA_NIC_HANDLER=cpu_host_memory
NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=ib
NCCL_SOCKET_IFNAME=ib
```

## Results On `/workspace/hostfile2`

Hosts:

```text
titan-cs-aus-460.reviz.ai2.in
titan-cs-aus-461.reviz.ai2.in
```

| Source allocation | Route mode | Result |
| --- | --- | --- |
| `olmo_symm_mem.empty(...)` | cross-node | Pass |
| `torch.distributed._symmetric_memory.empty(...)`, backend `NVSHMEM` | cross-node | Pass |
| regular `torch.cuda` tensor | cross-node | Hangs after `starting rowwise_dispatch_put` |
| regular `torch.cuda` tensor | intra-node | Pass |
| torch symmetric tensor, backend `CUDA` | n/a | Backend unavailable in this Torch build |

Representative commands:

```bash
# Pass: OLMo symmetric source, cross-node.
bash /workspace/beaker-toolbox/run_script_remotely.sh \
  /workspace/hostfile2 \
  /workspace/beaker-toolbox/node_cmd-repro-olmo-symm-ibgda.sh \
  "--source-kind olmo --rows 8 --dim 128 --iters 1 --nblocks 1"

# Pass: Torch symmetric NVSHMEM source, cross-node.
bash /workspace/beaker-toolbox/run_script_remotely.sh \
  /workspace/hostfile2 \
  /workspace/beaker-toolbox/node_cmd-repro-olmo-symm-ibgda.sh \
  "--source-kind torch --torch-symm-backend NVSHMEM --rows 8 --dim 128 --iters 1 --nblocks 1"

# Hangs: regular CUDA source, cross-node.
timeout -s INT 180 bash /workspace/beaker-toolbox/run_script_remotely.sh \
  /workspace/hostfile2 \
  /workspace/beaker-toolbox/node_cmd-repro-olmo-symm-ibgda.sh \
  "--source-kind regular --rows 8 --dim 128 --iters 1 --nblocks 1"

# Pass: regular CUDA source, intra-node.
bash /workspace/beaker-toolbox/run_script_remotely.sh \
  /workspace/hostfile2 \
  /workspace/beaker-toolbox/node_cmd-repro-olmo-symm-ibgda.sh \
  "--source-kind regular --peer-mode intra-node --rows 8 --dim 128 --iters 1 --nblocks 1"
```

## Interpretation

This does not mean that the NVSHMEM PUT API generally requires the source to be
symmetric. The API-level rule is that the remote destination must be symmetric;
the local source must be accessible to the operation, which can include
symmetric or registered memory.

The observed requirement is narrower:

```text
For this GPU-initiated, inter-node IBGDA rowwise PUT path, the source pointer
must be NVSHMEM-visible / registered. A normal PyTorch CUDA allocation is not
sufficient on this stack.
```

This explains why regular CUDA sources can pass intra-node tests but fail or
hang as soon as the route crosses nodes and uses the IBGDA transport.

## Impact On Rowwise EP

For non-FP8 rowwise dispatch, staging `moe_inp` through an OLMo symmetric buffer
before `rowwise_dispatch_put(...)` is expected to avoid the inter-node IBGDA
source-memory failure.

The same issue can appear in backward paths that call `rowwise_dispatch_put(...)`
from an autograd gradient tensor, such as rowwise combine backward. Those sources
are also regular PyTorch CUDA tensors unless explicitly staged or otherwise
allocated from NVSHMEM-visible memory.

## OLMo Training Failure Isolation

Training command:

```bash
bash /workspace/beaker-toolbox/run_script_remotely.sh \
  /workspace/hostfile2 \
  /workspace/beaker-toolbox/node_cmd-ablation-train-general.sh \
  OLMoE3-dev-260429-l001
```

With ad hoc rowwise debug prints enabled:

```bash
OLMO_ROWWISE_DEBUG_PRINT=1
OLMO_ROWWISE_DEBUG_SYNC=1
```

the `ibgda_poll_cq failed with error=5` failure was isolated to combine
backward, not dispatch forward or combine forward.

The failing operation was:

```text
_RowwiseCombineWeightedAutograd.backward
  -> symm_mem_vdev2d_kernels.rowwise_dispatch_put(..., probs=probs)
  -> dispatchRowsPutWeighted
```

`dispatchRowsPutWeighted` computes `grad_out * probs` into CUDA shared memory
and then calls `nvshmemx_putmem_warp` with the shared-memory row pointer as the
PUT source. Under IBGDA this source is not NVSHMEM-visible/registered, so making
only the Python input tensors symmetric is not sufficient for this weighted
kernel path.

The working non-FP8 fix is:

1. Allocate symmetric rowwise staging buffers automatically for inter-node EP:
   `dispatch_in` and `combine_gather`.
2. In combine backward, materialize weighted routes into symmetric
   `combine_gather` scratch:

   ```python
   symm_weighted_routes[:] = grad_out[:, None, :] * probs[:, :, None]
   ```

3. Flatten `[num_rows, top_k, hidden]` into `[num_rows * top_k, hidden]`,
   flatten the row/rank maps the same way, and call the unweighted
   `rowwise_dispatch_put(...)` path.

That avoids `dispatchRowsPutWeighted` entirely for the IBGDA-sensitive path.

`combine_out` is intentionally separate and is not auto-enabled for inter-node
EP. The IBGDA issue is about PUT/GET source or gather scratch visibility, not
the final combined output tensor. `combine_out` can still be forced symmetric
with `OLMO_MOE_ROWWISE_SYMM_COMBINE_OUT=1` or the block config knob
`ep_no_sync_rowwise_symm_combine_out=True`, but the default keeps it as a normal
CUDA allocation.

The current rowwise symmetric-memory knobs are:

```text
OLMO_MOE_ROWWISE_SYMM_DISPATCH_IN       default: auto, true only for inter-node EP
OLMO_MOE_ROWWISE_SYMM_COMBINE_GATHER    default: auto, true only for inter-node EP
OLMO_MOE_ROWWISE_SYMM_COMBINE_OUT       default: false
```

For EP <= 8 / intra-node EP, the auto path leaves dispatch input and combine
gather as regular CUDA tensors, preserving the previous fast path.

## Combine Gather Optimization

The first safe IBGDA fix cloned the symmetric `combine_gather` result into a
normal saved tensor for `grad_probs`. That made correctness easy, but it added a
large per-block `[num_tokens, top_k, hidden]` copy.

The current implementation avoids that clone by saving the symmetric
`combine_gather` view directly in the autograd context:

```text
rowwise_combine_get(..., gathered_out=combine_gather)
ctx.save_for_backward(..., gathered_routes=combine_gather_view)
```

This is still necessary for inter-node IBGDA. A trial that used a regular CUDA
`gathered_out` for `rowwise_combine_get` wedged in the next rowwise dispatch
during the dry-run. In other words, the optimization is "save the symmetric
gather scratch directly", not "make gathered_out regular".

Verification after the fix:

```text
Dry-run complete
Starting epoch 1...
```

No `ibgda_poll_cq failed with error=5` appeared in the clean run.

## Follow-up OOM Check

A later training run reached step 8 and then OOMed during `loss.backward()`.
That is suspicious because rowwise capacities are static for this setup, so the
steady-state peak should not grow monotonically across training steps.

One bug found during review: the first combine-backward fix saved the returned
`combine_out` view on the custom autograd context. Since `combine_out` is also
the autograd output, storing it on `ctx` can create an avoidable lifetime cycle
around the graph output. It is also unnecessary for the IBGDA fix: the fixed PUT
source is the weighted-route `combine_gather` scratch, not `combine_out`.

The current mitigation is:

- Do not store the returned `combine_out` view on `_RowwiseCombineWeightedAutograd`
  context.
- Clear large tensor attributes from rowwise autograd contexts at the end of
  backward.
- Keep `combine_gather` only as the symmetric scratch used to source the
  unweighted PUT in combine backward.

If memory still grows after this, the next debug step is to print allocated and
reserved memory at the beginning/end of each training step and around each
rowwise custom autograd backward. The expected result is a flat post-step
allocated baseline after optimizer state initialization.

After removing the `ctx.combine_out` reference, the same two-node command ran
past the previous failure point:

```text
step 10: system/GPU active mem = 80.51 GiB, reserved = 86.43 GiB
step 20: system/GPU active mem = 80.51 GiB, reserved = 86.43 GiB
step 30: system/GPU active mem = 80.51 GiB, reserved = 86.43 GiB
step 40: system/GPU active mem = 80.51 GiB, reserved = 86.43 GiB
```

The run was intentionally stopped after confirming step 40. The old step-8 OOM
signature did not reproduce, and the reported CUDA memory peak was flat across
the sampled steps.

## Verification After Buffer Split

After splitting `combine_gather` from `combine_out` and removing the extra clone,
the two-node `OLMoE3-dev-260429-l001` run on `/workspace/hostfile2` completed
dry-run and ran past step 20:

```text
step 1:  system/GPU active mem = 78.75 GiB, reserved = 84.51 GiB
step 10: system/GPU active mem = 78.75 GiB, reserved = 84.51 GiB
step 20: system/GPU active mem = 78.75 GiB, reserved = 84.51 GiB
```

No `ibgda_poll_cq failed with error=5` appeared, and the post-step memory
baseline stayed flat through the sampled steps.

Intra-node smoke tests on a single 8-GPU node also passed with regular CUDA
source/gather memory:

```bash
# regular CUDA PUT source, intra-node routes.
# hostfile_codex_single was a temporary one-line hostfile containing
# titan-cs-aus-460.reviz.ai2.in.
bash /workspace/beaker-toolbox/run_script_remotely.sh \
  /workspace/hostfile_codex_single \
  "NUM_GPUS_PER_WORKER=8 PORT=10089 /workspace/beaker-toolbox/node_cmd-repro-olmo-symm-ibgda.sh" \
  "--op dispatch --source-kind regular --peer-mode intra-node --rows 16 --dim 128 --iters 2 --nblocks 1"

# regular CUDA combine output and regular CUDA gathered_out, intra-node routes.
bash /workspace/beaker-toolbox/run_script_remotely.sh \
  /workspace/hostfile_codex_single \
  "NUM_GPUS_PER_WORKER=8 PORT=10090 /workspace/beaker-toolbox/node_cmd-repro-olmo-symm-ibgda.sh" \
  "--op combine --out-kind regular --gather-kind regular --peer-mode intra-node --rows 16 --dim 128 --iters 2 --nblocks 1"
```

Both completed without NVSHMEM/IBGDA failure.
