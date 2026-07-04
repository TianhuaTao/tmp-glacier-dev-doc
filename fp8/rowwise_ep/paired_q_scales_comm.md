# Rowwise FP8 Paired Q/Scales Communication

Date: 2026-07-03

## Scope

This note tracks a new rowwise FP8 EP communication optimization: moving the
MXFP8 q payload and its row scales through one route traversal instead of two.

Relevant code paths:

- `OLMo-core/src/olmo_core/kernels/symm_mem_vdev2d.py`
- `OLMo-core/src/olmo_core/kernels/cuda/olmo_symm_mem_rowwise_kernels.cuh`
- `OLMo-core/src/olmo_core/kernels/cuda/olmo_symm_mem_rowwise.cuh`
- `OLMo-core/src/olmo_core/nn/moe/v2/comm.py`
- `OLMo-core/src/test/nn/moe/v2/rowwise_fp8_nvshmem_smoke.py`

## Current Behavior

Forward FP8 dispatch starts with a high-precision row tensor and writes MXFP8
payloads to the rank-major expert buffer:

```text
quantize rows -> qdata, scales
rowwise_dispatch_put(qdata, out_q)
rowwise_dispatch_put(scales, out_scales)
```

Both PUTs use the same route map. The first moves the large q row
(`float8_e4m3fn`, width `d_model`), and the second moves the much smaller scale
row (`float8_e8m0fnu`, width `d_model / block_size`).

Forward FP8 combine has the symmetric pattern:

```text
rowwise_gather_get(expert_out_q, gathered_q)
rowwise_gather_get(expert_out_scales, gathered_scales)
reduce/dequantize gathered q+scales into bf16/fp32 combine output
```

Profiler names are confusing because both launches use the generic
`dispatchRowsPut` or gather kernel symbol. The kernel only sees byte rows; it
does not know whether a row is q or scales.

## Why This Matters

For `d_model=4096` and `block_size=32`:

```text
q row bytes      = 4096
scale row bytes  = 128
```

If runtime were dominated only by payload bytes, the scale transfer would be
close to 1/32 of the q transfer. On inter-node IBGDA, observed timings can be
much closer:

```text
dispatchRowsPut q      ~1.58 ms
dispatchRowsPut scales ~1.06 ms
```

This suggests a large fixed per-route/per-RMA/per-launch component. Both q and
scales currently pay:

- route-map traversal
- validity checks
- peer lookup
- collective launch overhead
- one `nvshmemx_putmem_warp` or `nvshmemx_getmem_warp` per valid route

The scale payload is small, but it still walks the same number of routes.

## Level 1 Prototype: Paired Q/Scales, Separate Layout

The lowest-risk prototype keeps q and scales in separate tensors but combines
their communication into one kernel:

```text
for route in routes:
    resolve peer/source/destination once
    put q row
    put scales row
```

and:

```text
for route in routes:
    resolve peer/source/destination once
    get q row
    get scales row
```

Expected benefits:

- one kernel launch instead of two
- one route-map traversal instead of two
- one peer lookup per route instead of two
- simpler q/scales ordering

Expected limitation:

- still two NVSHMEM RMA operations per route

This is the first experiment to run because it does not change the storage
contract consumed by grouped GEMM, q/scales leases, or the MXFP8 reduce path.

## Level 2 Prototype: Packed Q+Scales Rows

The higher-ceiling design packs q and scales into one row payload:

```text
[q bytes][padding][scale bytes][row padding]
```

Then each route needs one RMA operation:

```text
put packed row
get packed row
```

This can reduce per-route RMA issue overhead, but it is more invasive because
the current compute path expects separate contiguous q and scales tensors.

Possible consumers:

- teach grouped GEMM / prequantized-LHS wrappers to consume packed rows
- unpack packed rows into contiguous q/scales before compute
- fuse combine GET with dequantize/reduce so packed rows never become public

The unpack option is easiest but may give back much of the communication win.
The fused combine option is a good first packed target because combine already
reduces/dequantizes after communication and does not need to expose an expert
GEMM input layout.

## Alignment And Layout

NVSHMEM byte copies can copy arbitrary byte counts, but performance and later
vectorized loads benefit from explicit alignment. A packed row should define:

```text
q_offset = 0
scale_offset = align_up(q_bytes, A)
copy_bytes = scale_offset + scale_bytes
row_stride_bytes = align_up(copy_bytes, B)
```

Where `A`/`B` should be benchmarked. Reasonable first choices are 16, 64, or
128 bytes. The row stride should be explicit and not inferred from logical
`d_model`, because different model widths have different alignment behavior.

Examples:

```text
d_model=4096, block_size=32:
  q_bytes=4096, scale_bytes=128, copy_bytes=4224

d_model=6144, block_size=32:
  q_bytes=6144, scale_bytes=192, copy_bytes=6336
```

Both examples are naturally 64-byte aligned, but future dimensions should not
rely on luck.

## Benchmark Plan

Benchmark all variants with the same route map, rows, top-k, and nblocks:

```text
dispatch_scaled_two_put
dispatch_scaled_paired_put
combine_scaled_two_get
combine_scaled_paired_get
roundtrip_scaled_two
roundtrip_scaled_paired
```

For `OLMoE3-dev-260614-u002.py`, use the production-sized dry-run payload:

```text
rows              = MICRO_BSZ * SEQUENCE_LENGTH = 2 * 8192 = 16384
dim               = D_MODEL = 4096
top_k             = 4
valid route rows  = rows * top_k = 65536
capacity rows     = valid route rows * EP_NO_SYNC_CAPACITY_FACTOR = 81920
nblocks           = ROWWISE_A2A_NBLOCKS = 128
q row bytes       = 4096
scale row bytes   = 128
```

Run patterns:

- single-node self/ring to measure kernel/route overhead without IB
- two-node `remote_node` to measure IBGDA behavior

Measure:

- median and max elapsed time across ranks
- bitwise q/scales parity against the existing two-op path for dispatch
- bitwise gathered q/scales parity against the existing two-op path for combine
- bitwise final dequantized/reduced output parity for combine
- sensitivity to `rows`, `top_k`, `d_model`, `block_size`, and `nblocks`

The usual bf16-vs-MXFP8 `max_err` smoke check is not an implementation parity
check. It includes ordinary MXFP8 quantization loss and grows with activation
magnitude. Use an exact byte comparison between paired and two-op
implementations to validate the communication change.

## Integration Criteria

Only consider replacing the production path if:

- parity matches the existing q/scales path
- paired dispatch improves or is neutral on single-node
- paired dispatch improves inter-node remote-node timings
- paired combine improves inter-node remote-node timings
- no new symmetric-memory lifetime ownership is introduced

If paired separate-layout helps only modestly, the next optimization should be
a packed-row combine prototype rather than immediately changing dispatch GEMM
layout.

## Prototype Results: 2026-07-03

Prototype implemented:

- `rowwise_dispatch_put_pair`
- `rowwise_dispatch_put_scaled_pair`
- `rowwise_gather_get_pair`
- `rowwise_combine_get_scaled_pair`

The prototype keeps q and scales as separate tensors and performs two RMA
operations per route inside one kernel.

### Parity

Strict paired-vs-two-op byte parity passed:

```text
single-node dispatch_scaled paired_put: strict_max_byte_diff=0
single-node combine_scaled paired_get:  strict_max_byte_diff=0
two-node dispatch_scaled paired_put:    strict_max_byte_diff=0
two-node combine_scaled paired_get:     strict_max_byte_diff=0
```

The two-node bf16-vs-MXFP8 `max_err` was `3.875` for the synthetic smoke input.
That is not an implementation mismatch; it is the normal quantization error
from comparing dequantized MXFP8 to the original bf16 source at rank-dependent
values up to about 32.4. The byte-parity check is the relevant correctness
signal for this optimization.

### Timings

All timings below use the u002 payload:

```text
rows=16384, dim=4096, top_k=4, capacity=81920, nblocks=128
valid route rows=65536
q row bytes=4096, scale row bytes=128
```

Single-node, 8 ranks, ring:

```text
dispatch two_put       0.782 ms
dispatch paired_put    0.748 ms
combine two_get        1.571 ms
combine paired_get     1.555 ms
roundtrip two/two      1.483 ms
roundtrip paired/pair  1.437 ms
```

Two-node, 16 ranks, `remote_node`:

```text
dispatch two_put       64.346 ms
dispatch paired_put    64.925 ms
combine two_get        65.018 ms
combine paired_get     65.886 ms
```

The inter-node numbers are effectively neutral to slightly worse for the
paired separate-layout prototype. This supports the hypothesis that the main
IBGDA cost here is not just duplicated kernel launch/route traversal; keeping
two RMA operations per route still pays most of the expensive part. The next
prototype should therefore focus on packed q+scales rows so each route can use
one RMA operation, with explicit row-byte alignment.

## Packed Dispatch Prototype: 2026-07-03

Prototype implemented:

- `pack_rowwise_mxfp8_rows`
- `unpack_rowwise_mxfp8_rows`
- `rowwise_dispatch_put_scaled_packed`
- `rowwise_fp8_nvshmem_smoke.py --dispatch-impl packed_put`

This is a dispatch-only prototype. The public expert-buffer layout remains the
existing separate `out_q` and `out_scales` tensors:

```text
bf16 input
  -> quantize to q/scales
  -> pack [q bytes][aligned scale bytes] into symmetric uint8 rows
  -> one rowwise_dispatch_put of packed rows
  -> unpack packed destination rows back to out_q/out_scales
```

For the u002 shape, the packed row is:

```text
q bytes          = 4096
scale bytes      = 128
scale offset     = align_up(4096, 128) = 4096
packed row bytes = align_up(4096 + 128, 128) = 4224
```

So there is no padding for the current `d_model=4096, block_size=32` case. The
helpers still keep the alignment explicit because other model widths may need
padding.

### Parity

Strict packed-vs-two-op dispatch byte parity passed:

```text
single-node dispatch_scaled packed_put: strict_max_byte_diff=0
two-node dispatch_scaled packed_put:    strict_max_byte_diff=0
```

The strict comparison byte-compares communicated q/scales against the existing
two-PUT implementation. The normal bf16-vs-MXFP8 smoke `max_err` is still only
a quantization sanity check.

### Timing Notes

Do not interpret the earlier `dispatch_scaled` two-node wall time as a pure IB
kernel duration. In the smoke harness it includes the full scaled correctness
path around dispatch, and it uses an all-remote stress route map. It is useful
for relative smoke comparison, but it is not the same measurement as the
`dispatchRowsPut` kernel duration visible in an nsys profile of the training
step.

With the u002 payload, single-node 8-rank ring:

```text
dispatch_scaled two_put     0.912 ms
dispatch_scaled packed_put  1.737 ms, strict_max_byte_diff=0
```

Packed is slower on one node because the extra pack/unpack copies dominate
when there is no IB route/RMA bottleneck.

With the same u002 payload, two-node 16-rank `remote_node` stress route:

```text
dispatch_scaled two_put     64.075 ms
dispatch_scaled packed_put  33.518 ms, strict_max_byte_diff=0
```

Under this stress-smoke boundary, packed dispatch is roughly one rowwise PUT
instead of two. This supports the route/RMA-count hypothesis, but the absolute
number is larger than the profiler-level training numbers and should not be
used as a production latency estimate.

Raw rowwise PUT microbenchmarks under the same two-node stress route, with
prefilled symmetric source, no destination zeroing, and no raw pre/post
barriers:

```text
q row only,      dim=4096: 31.930 ms
scale row only,  dim=128:  30.979 ms
packed q+scale, dim=4224: 31.339 ms
```

The raw stress result is almost independent of payload size, which is exactly
the warning sign that this route map and measurement boundary are dominated by
per-route/per-RMA behavior. It also explains why packing q+scales can help even
though it moves slightly more bytes than q alone.

### Integration Notes

This prototype is not a production switch yet. Inter-node packed dispatch needs
both the packed source and packed destination to be symmetric. The smoke harness
allocates those symmetric uint8 buffers explicitly. A production integration
should add proper symmetric lifetime-managed packed scratch buffers rather than
allocating ad hoc temporary tensors.

The easiest production-safe path is likely:

- keep the existing separate q/scales expert-buffer layout for grouped GEMM
- add optional lifetime-managed packed dispatch source/destination leases
- pack after quantization, run one packed PUT, unpack into the existing q/scales
  expert buffers
- gate the path behind an explicit experimental config/env switch until full
  training-step profiles confirm a real win

If pack/unpack overhead becomes too large, the next design step is to teach the
consumer path to read packed q/scales directly, or to fuse packed combine GET
with dequantize/reduce so the packed layout does not have to become a public
expert-GEMM layout.
