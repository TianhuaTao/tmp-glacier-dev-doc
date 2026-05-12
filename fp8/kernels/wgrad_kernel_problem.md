# Rowwise MXFP8 Grouped Wgrad Kernel Problem

Date: 2026-05-06

Status update: this is now a problem-framing and historical design note, not
the current implementation plan. For the active OLMo rowwise FP8 path we are
not pursuing an exact natural-layout MXFP8 Wgrad kernel. The current production
Wgrad choice remains:

```text
MXFP8 operands -> 2 global DQ kernels -> BF16 grouped_mm Wgrad
```

That keeps Wgrad simple, keeps gradients in the expected BF16/high-precision
training path, and avoids a large custom-kernel project while we focus on
forward/dgrad, communication payloads, cache refresh, and compiler islands.

If we reopen FP8-native Wgrad, the next viable direction is no longer "consume
natural rowwise scales directly." Instead, give up the natural scale layout and
requantize/repack into a Wgrad-friendly MXFP8 layout whose scale factors are
grouped along the Wgrad GEMM reduction dimension, then use CUTLASS/DeepGEMM
SM100 block-scaled MMA.

## 2026-05-09 Natural-Scale Prototype Result

We prototyped exact-natural CUDA/C++ kernels that consumed:

```text
a_q      : [total_M, K]
dy_q     : [total_M, N]
a_scale  : [total_M, K / 32]
dy_scale : [total_M, N / 32]
offs     : [G]
out      : [G, K, N]
```

The fastest version locally dequantized MXFP8 tiles to BF16 in shared memory
and used BF16 WMMA tensor cores. It included direct E4M3+E8M0 -> BF16 bit
construction and a tuned 128x256 CTA tile. It was correct, but still much slower
than the current global-DQ + BF16 grouped-mm fallback.

B200 timings, `G=4`, `M_e=256`, `total_M=1024`, BF16 output:

```text
K=N=2048
  best exact-natural WMMA Wgrad       0.380 ms
  global DQ + BF16 grouped_mm Wgrad   0.118 ms

K=N=4096
  best exact-natural WMMA Wgrad       1.449 ms
  global DQ + BF16 grouped_mm Wgrad   0.334 ms

K=N=8192
  best exact-natural WMMA Wgrad       5.522 ms
  global DQ + BF16 grouped_mm Wgrad   1.232 ms
```

Conclusion:

- Exact natural scales are not a promising implementation target.
- The natural prototype code should not live in `olmo_core.kernels`; it was
  removed after this experiment.
- The performance problem is not the standalone DQ kernels alone. Dequantization
  was tiny relative to the highly tuned BF16 grouped GEMM on large shapes.
- To beat the fallback, we need native MXFP8 block-scaled MMA. That requires a
  Wgrad-friendly scale layout, which means requantizing/repacking rather than
  preserving the natural rowwise scales.

Why native MXFP8 MMA does not directly fit the natural layout:

```text
Wgrad: out = A.T @ dY
logical GEMM reduction dimension = token axis M

natural scales:
  A_scale[m, k_block]
  dY_scale[m, n_block]
```

For one output tile `[k_block, n_block]`, the scale product changes for every
token `m`. SM100 block-scaled MMA expects scale factors with a block granularity
along GEMM-K that is at least the MMA K quantum. The natural Wgrad scale layout
therefore does not match the hardware/CUTLASS block-scaled MMA contract without
repacking.

The short version of the kernel problem, if we ever reopen it, is that a fully
FP8-native Wgrad would need a grouped kernel for

```text
MXFP8 activations x MXFP8 output gradients -> BF16 or FP32 weight gradient
```

The old version of this note targeted the natural rowwise layout already
produced by the MoE dispatch/combine/SwiGLU path. That target is now rejected by
the prototype result above. A future FP8-native Wgrad path should start from a
Wgrad-layout requant/repack design, probably using DeepGEMM or CUTLASS SM100
block-scaled grouped GEMM as the execution backend.

## Historical Prototype Direction

If this work is reopened later, do not build the natural-layout Wgrad prototype
as a plain Triton kernel that
manually dequantizes inside each tile and then calls regular BF16 `tl.dot`.
That removes global DQ kernels, but it does not use native MX8xMX8 scaled MMA,
so it is the wrong performance target.

Any future prototype should be CUTLASS/FBGEMM/DeepGEMM-backed at minimum:

- use native Blackwell block-scaled MMA when the operands can be represented in
  the scale layout the hardware path expects
- expose a grouped Wgrad-shaped interface even if the first implementation
  requires Wgrad-layout requantized/repacked operands
- keep any fallback/proof-only kernel out of the default training path

The old `OLMO_MXFP8_WGRAD_CUTLASS_2D2D=1` / `OLMO_MXFP8_WGRAD_2D2D=1` path was
removed from the code. It reached an MX8xMX8 grouped GEMM backend, but only after
transposing and reblocking operands, which erased the benefit in the actual
training path.

Quick B200 comparison with operands already prequantized/transposed:

```text
G=8, M_e=512, K=1024, N=1024
  CUTLASS/FBGEMM 2D/2D MX8 Wgrad-shaped path ~0.31 ms
  global DQ + BF16 grouped Wgrad              ~0.08 ms

G=8, M_e=1024, K=4096, N=4096
  CUTLASS/FBGEMM 2D/2D MX8 Wgrad-shaped path ~0.40 ms
  global DQ + BF16 grouped Wgrad             ~0.23 ms
```

This says two things:

- 2D/2D is a real CUTLASS/FBGEMM MX8 path, but it is not automatically faster
  than the current fallback for these shapes.
- If we want a compelling default, we probably need a Wgrad-specific CUTLASS
  mainloop/interface, not just a repack into the existing grouped GEMM.

## Why The 2D/2D CUTLASS Path Was Removed

The 2D/2D path was useful as a benchmark, but it was the wrong implementation
shape for the production rowwise EP path.

Why it should not be the target:

- It requires transposed q/scales side payloads.
- It needs per-group token counts divisible by 32.
- It can require extra transpose+quantize work, which may erase the DQ savings.
- It is awkward for combine-backward, which naturally produces rowwise
  `[total_M, N]` q/scales, not transposed token-dimension q/scales.
- The opt-in path did host-side offset inspection before saving transposed LHS
  payloads.

Current choice: use only global DQ + BF16 grouped Wgrad. A natural-layout
MXFP8 grouped Wgrad kernel is not on the active roadmap. This keeps the
training path simple and avoids side payloads that are not part of the current
design.

## Current MoE FP8 Path

For a routed expert linear, the forward math is:

```text
Y_e = A_e @ W_e
```

where:

- `e` is the expert id
- `A_e` is the token slice routed to expert `e`
- `W_e` is that expert's weight
- rows for all experts are packed into one jagged matrix
- `offs[e]` is the cumulative row count through expert `e`

The forward grouped GEMM shape is:

```text
A      : [total_M, K]       high precision logical tensor
W      : [G, K, N]          expert weights
offs   : [G] int32          cumulative row counts
Y      : [total_M, N]
```

In the rowwise FP8 path, `A` is represented as MXFP8 rowwise q/scales:

```text
A_q      : [total_M, K]        float8_e4m3fn
A_scale  : [total_M, K / 32]   float8_e8m0fnu
```

Each row has one scale per contiguous feature block of 32 values.

The desired forward/backward high-level flow is:

```text
forward:
  bf16 input
    -> quantize rows to MXFP8 once
    -> dispatch q/scales
    -> MXFP8 grouped up/gate GEMM -> bf16
    -> SwiGLU + quantize rows to MXFP8
    -> MXFP8 grouped down GEMM -> bf16
    -> combine q/scales / dequantize at the outer boundary

backward:
  combine backward should produce MXFP8 grad payload
    -> down GEMM backward consumes MXFP8 grad_out
    -> SwiGLU backward produces MXFP8 grad_up_gate
    -> up/gate GEMM backward consumes MXFP8 grad_out
```

The dgrad half is already mostly in the right shape: the backward dgrad for
`A` can use the existing MXFP8 grouped forward kernel with `grad_out` as the
LHS and `W.T` as the RHS.

The Wgrad half is the missing piece.

## Current Wgrad Problem

For a grouped linear:

```text
Y_e = A_e @ W_e
```

the expert weight gradient is:

```text
dW_e = A_e.T @ dY_e
```

Current OLMo FP8 wrapper:

- uses MXFP8 grouped GEMM for forward
- uses MXFP8 grouped GEMM for dgrad when possible
- falls back to high-precision `F.grouped_mm` for Wgrad

That fallback forces global dequantization of FP8 operands before Wgrad:

```text
A_q/A_scale       -> DQ -> A_bf16
dY_q/dY_scale     -> DQ -> dY_bf16
A_bf16.T @ dY_bf16 -> dW
```

This is exactly the overhead we are trying to remove. In profiler traces, the
FP8 backward became slower than BF16 largely because `_ScaledGroupedMMQFunction`
backward materializes high-precision operands for Wgrad. The observed example
was:

```text
BF16 _GroupedMMWithBuffersFunctionBackward: 3.87 ms
FP8  _ScaledGroupedMMQFunctionBackward    : 6.68 ms
```

Inside the FP8 backward, there were two standalone
`_triton_mxfp8_dequantize_dim0` kernels at about 1.5 ms each. Those kernels are
pure overhead for the target design.

## Required Kernel

We want a grouped Wgrad op that consumes the natural rowwise MXFP8 payloads:

```python
mx8mx8bf16_grouped_wgrad(
    a_q,          # float8_e4m3fn, [total_M, K]
    dy_q,         # float8_e4m3fn, [total_M, N]
    a_scale,      # float8_e8m0fnu, [total_M, ceil_div(K, 32)]
    dy_scale,     # float8_e8m0fnu, [total_M, ceil_div(N, 32)]
    offs,         # int32, [G], cumulative row counts
    out=None,     # optional bf16 or fp32, [G, K, N]
    *,
    out_dtype=torch.bfloat16,
    accumulate=False,
    num_sms=None,
) -> Tensor       # [G, K, N]
```

`M_sizes` instead of `offs` is also fine if that matches the implementation
better, but the OLMo call sites naturally have `offs`. If the kernel wants
`M_sizes`, it should compute them on device or accept a precomputed device
tensor. There should be no host-side offset inspection.

The mathematical contract is:

```text
start_e = 0 if e == 0 else offs[e - 1]
end_e   = offs[e]

A(m, k)  = fp8_to_float(a_q[m, k])  * e8m0_to_float(a_scale[m, k // 32])
dY(m, n) = fp8_to_float(dy_q[m, n]) * e8m0_to_float(dy_scale[m, n // 32])

out[e, k, n] = sum_{m=start_e}^{end_e - 1} A(m, k) * dY(m, n)
```

Expected implementation details:

- accumulate in FP32 internally
- output BF16 by default to match current expert weight gradients
- optional FP32 output/accumulation is useful if cheap, because FBGEMM's BF16
  Wgrad op already has an `output_accum=True` mode
- support zero-token experts
- support arbitrary per-expert `M_e = end_e - start_e`, without requiring
  `M_e % 32 == 0` in the public contract
- no global BF16 materialization of `A` or `dY`
- no global transposed q/scales side buffers
- no host synchronization to inspect `offs`

## Explicit Non-Goal: The 2D/2D Trick

There used to be an experimental path in OLMo that expressed Wgrad through the
existing MXFP8 grouped GEMM by prequantizing transposed operands:

```text
A.T  -> q_t/scales_t rowwise over token dimension
dY.T -> q_t/scales_t rowwise over token dimension
```

Then it uses the 2D/2D grouped mode where groups are along the contraction
dimension.

This is not the desired solution.

Problems with the 2D/2D workaround:

- it requires extra transposed q/scales payloads
- it adds extra quantization work
- it only works cleanly when every per-expert token count is a multiple of 32
- the current opt-in path inspects offsets on the host before attempting it
- it is awkward for combine-backward -> down-Wgrad because combine backward
  naturally produces rowwise q/scales for `[total_M, N]`, not transposed
  q/scales over token dimension

For this handoff, assume the old host-inspecting 2D/2D trick is rejected, and
also assume the exact natural-rowwise-scale kernel is rejected. The active
direction, if we pursue FP8-native Wgrad, is a deliberate Wgrad-layout
requant/repack path that feeds native MXFP8 block-scaled MMA.

## Why Natural Rowwise Wgrad Is Hard

Forward MXFP8 GEMM has a friendly scale layout:

```text
A      : [M, K]
A_scale: [M, K / 32]

W      : [K, N] or equivalent transposed storage
W_scale: scale blocks along the GEMM contraction dimension K
```

The scale blocks line up with the GEMM reduction dimension.

Wgrad changes the math to:

```text
dW = A.T @ dY
```

The logical GEMM is:

```text
A.T : [K, M]
dY  : [M, N]
dW  : [K, N]
```

The contraction dimension is now tokens `M`.

But the natural rowwise scales are:

```text
A_scale  : [M, K / 32]
dY_scale : [M, N / 32]
```

These scales are not scales over the Wgrad contraction dimension. For one
output tile `[k_block, n_block]`, the scale product varies by token row `m`:

```text
A scale for token m and k_block
dY scale for token m and n_block
```

That is the core kernel problem. A normal block-scaled GEMM mainloop may expect
scale factors laid out over the contraction dimension of the logical GEMM. The
natural rowwise Wgrad layout instead has two scale streams indexed by token row
and output feature block.

The main question for CUTLASS/FBGEMM experts is:

```text
Can CUTLASS's SM100 block-scaled GEMM machinery express this natural
scale layout directly, or does it require a custom mainloop/iterator?
```

If CUTLASS can express it, we should build a CUTLASS grouped op. If not, we
still want a fused custom kernel that performs dequantization inside the Wgrad
kernel rather than materializing full BF16 operands globally.

## What FBGEMM Already Has

References were cloned under `/workspace/ref`.

### MXFP8 grouped GEMM

FBGEMM has:

```text
torch.ops.fbgemm.mx8mx8bf16_grouped_mm(
    XQ, WQ, x_scale, w_scale, offsets, output=None
) -> Tensor
```

Relevant files:

```text
/workspace/ref/FBGEMM/fbgemm_gpu/experimental/gen_ai/src/quantize/quantize_defs.cpp
/workspace/ref/FBGEMM/fbgemm_gpu/experimental/gen_ai/src/quantize/cutlass_extensions/mx8mx8bf16_grouped.cu
/workspace/ref/FBGEMM/fbgemm_gpu/experimental/gen_ai/src/quantize/cutlass_extensions/mx8mx8bf16_grouped/mx8mx8bf16_grouped_common.cuh
```

The common header states that the op supports:

```text
1. XQ 2D, WQ 3D:
   XQ shape = (total_M, K), groups along M
   WQ shape = (G, K, N)
   output shape = (total_M, N)

2. XQ 2D, WQ 2D:
   XQ shape = (M, total_K), groups along K
   WQ shape = (N, total_K), groups along K
   output shape = (G, M, N)
```

It is CUTLASS-backed and uses:

```text
cutlass::arch::Sm100
cutlass::arch::OpClassBlockScaledTensorOp
cutlass::mx_float8_t<cutlass::float_e4m3_t>
InternalLayoutSFA / InternalLayoutSFB for scale factors
pointer-array grouped GEMM
```

This is useful as a template for an MXFP8 grouped op, but it is not a natural
rowwise Wgrad op.

### BF16/FP16 grouped Wgrad

FBGEMM also has:

```text
torch.ops.fbgemm.bf16bf16bf16_grouped_wgrad(
    X, W, M_sizes, output=None, output_accum=False, num_sms=None
) -> Tensor
```

Relevant files:

```text
/workspace/ref/FBGEMM/fbgemm_gpu/experimental/gen_ai/src/quantize/cutlass_extensions/bf16bf16bf16_grouped_wgrad.cu
/workspace/ref/FBGEMM/fbgemm_gpu/experimental/gen_ai/src/quantize/cutlass_extensions/bf16bf16bf16_grouped_wgrad/bf16bf16bf16_grouped_wgrad_common.cuh
```

The public schema is:

```text
bf16bf16bf16_grouped_wgrad(
    Tensor X,
    Tensor W,
    Tensor M_sizes,
    Tensor(a!)? output=None,
    bool output_accum=False,
    int? num_sms=None
) -> Tensor
```

Its pointer setup is very close to what we need structurally. For each group it
sets a problem shaped like:

```text
ProblemShape(N, K, M)
x_ptr      = X + offset_M * N
w_ptr      = W + offset_M * K
output_ptr = output + N * K * group_index
```

and computes:

```text
out[group] = X_group.T @ W_group
```

The limitation is dtype/layout: it consumes BF16/FP16 `X` and `W`, not MXFP8
q/scales.

### What does not appear to exist

Targeted searches in FBGEMM and CUTLASS did not find a ready-made op matching:

```text
mx8...wgrad
mxfp8...wgrad
float8...wgrad
```

So the likely path is not "call an existing FBGEMM op." The likely path is
"build a new FBGEMM/CUTLASS-style op using the two existing ops as templates."

## What CUTLASS Provides

CUTLASS has Blackwell/SM100 block-scaled grouped GEMM machinery and examples,
including MoE/scaled grouped GEMM examples under:

```text
/workspace/ref/cutlass/examples/python/CuTeDSL/cute/blackwell/kernel/moe/
/workspace/ref/cutlass/examples/75_blackwell_grouped_gemm/
/workspace/ref/cutlass/examples/92_blackwell_moe_gemm/
```

This means CUTLASS is almost certainly the right foundation. The uncertain
piece is whether the existing block-scaled mainloop can consume our natural
rowwise Wgrad scale layout directly.

## Why PyTorch `scaled_grouped_mm` Is Not Enough

The local PyTorch path used by OLMo is:

```text
torch.ops.aten._scaled_grouped_mm_v2.default(...)
```

This is the backend reached through `torch.nn.functional.scaled_grouped_mm` for
the MXFP8 grouped forward case. It is useful for forward and for dgrad when the
backward can be expressed as another forward-shaped grouped GEMM.

It does not solve this Wgrad problem:

- local testing found that autograd for `aten::_scaled_grouped_mm_v2` is not
  implemented
- even if it were, Wgrad with natural rowwise q/scales is not the same layout as
  the supported forward MXFP8 grouped GEMM
- the existing 2D/2D mode can express Wgrad only after producing transposed
  q/scales over the token/contraction dimension, which is the workaround this
  note rejects

So a native FP8 solution would need a new explicit Wgrad op, not just a
different call to `torch.nn.functional.scaled_grouped_mm`.

## Alternatives To A Full MXFP8 Wgrad Kernel

The full natural-layout MXFP8 grouped Wgrad kernel is no longer the active
target. OLMo controls the MoE FP8 dispatch/combine/autograd path, so if Wgrad
cost becomes important again, we can reduce or move overhead by changing what is
saved and what payloads cross custom autograd edges while still keeping the
actual Wgrad math on BF16 grouped-mm.

These alternatives are worth considering before reopening any custom Wgrad
kernel work.

### 1. Dual-format backward payloads

Today the important backward edge carries an MXFP8 tensor subclass:

```text
OlmoMXFP8Tensor(q, scales)
```

The grouped-mm backward then uses:

- `q/scales` for dgrad
- dequantized BF16 for Wgrad fallback

We can extend the payload to carry an optional high-precision alias:

```text
OlmoMXFP8Tensor(q, scales, hp_bf16=None)
```

Then combine backward and SwiGLU backward can return:

```text
OlmoMXFP8Tensor(q, scales, hp_bf16=grad_out_bf16)
```

The grouped-mm backward would use:

```text
dgrad: q/scales
wgrad: hp_bf16
```

This removes the Wgrad dequantization of `grad_out` without changing Wgrad math.
It is especially attractive because `grad_out_bf16` often exists naturally in
the backward producer before quantization.

Examples:

```text
combine backward:
  incoming combined grad is BF16
  per-route expert-output grad can be produced as BF16
  same BF16 tensor is quantized to q/scales for down dgrad
  return q/scales + BF16 side payload

SwiGLU backward:
  grad_up_gate is produced in BF16/FP32 math
  same tensor is quantized to q/scales for up/gate dgrad
  return q/scales + BF16 side payload
```

Pros:

- likely easy relative to a new CUDA Wgrad kernel
- removes one of the two current global DQ kernels from Wgrad
- keeps dgrad FP8-native
- BF16 side tensor is backward-temporary, not a forward activation save

Cons:

- Wgrad still needs the LHS activation in BF16
- if the producer currently fuses directly into q/scales without materializing
  BF16, this adds a BF16 temporary
- does not eliminate the full Wgrad problem by itself

This is probably the best first experiment.

### 2. Save selected BF16 forward activations

The other Wgrad operand is the forward LHS activation.

For down projection Wgrad:

```text
dW_down = hidden.T @ grad_down_out
```

`hidden` is the SwiGLU output and is already produced during forward before the
down projection LHS is quantized. We can optionally save:

```text
hidden_bf16 : [total_M, H]
```

Then Wgrad can use:

```text
hidden_bf16.T @ grad_down_out_bf16
```

without dequantizing `hidden_q/hidden_scales` in backward.

For up/gate Wgrad:

```text
dW_up_gate = dispatch_out.T @ grad_up_gate
```

`dispatch_out` is trickier. In the FP8 EP path, the received expert input exists
naturally as q/scales after dispatch, not as BF16. Saving BF16 would require one
of:

- restoring a BF16 dispatch output mirror buffer
- dequantizing the received q/scales once in forward into a compact BF16 save
- changing dispatch to produce both q/scales and a BF16 save buffer

The first option reintroduces the huge buffer we removed. The second/third
options may still be reasonable if the BF16 save is compact, optional, and
mostly used under activation checkpointing.

Pros:

- lets existing BF16 grouped Wgrad run without DQ for saved operands
- for down projection, the BF16 activation already exists naturally
- can be enabled selectively per projection

Cons:

- persistent forward activation memory can be expensive without checkpointing
- BF16 save costs about `2 * numel` bytes; MXFP8 q/scales cost about
  `1.03125 * numel` bytes for block size 32
- up/gate LHS is not naturally BF16 on the expert rank in the FP8 dispatch path

This is likely good for the down projection first, and only conditionally useful
for up/gate.

### 3. Rely on activation checkpointing to make BF16 saves cheap

If the MoE block is activation-checkpointed, the original forward runs without
building the full autograd graph and the forward is recomputed during backward.
In that setting, saving BF16 LHS tensors inside the recomputed forward may have
much lower peak memory cost than saving them during the original forward.

That changes the tradeoff:

```text
without checkpointing:
  save BF16 LHS for every layer until backward reaches it

with checkpointing:
  recompute layer forward during backward
  save BF16 LHS briefly for that layer's local backward
```

This makes a BF16-save fallback much more attractive if the target training
configuration already checkpoints MoE blocks.

Open question:

```text
Does the debug/training path always checkpoint the relevant MoE region?
```

If yes, selective BF16 saves may be a very pragmatic short-term fix.

### 4. Fused producer + Wgrad kernels

Instead of writing a generic grouped Wgrad kernel, we can fuse Wgrad into the
backward producer that naturally owns one operand.

Down projection:

```text
combine backward
  knows incoming combined grad
  knows route probabilities / token routing
  can produce grad_down_out
  could also accumulate dW_down = hidden.T @ grad_down_out
```

Up/gate projection:

```text
SwiGLU backward
  computes grad_up_gate
  could also accumulate dW_up_gate = dispatch_out.T @ grad_up_gate
```

This avoids materializing some intermediate BF16/FP8 payloads for Wgrad, and it
can use routing-specific knowledge. But it is still custom kernel work, just
specialized around combine/SwiGLU rather than exposed as a reusable grouped
Wgrad op.

Pros:

- potentially fastest for this exact MoE path
- can avoid writing/reading some intermediate Wgrad operands
- can exploit routing and projection-specific shapes

Cons:

- two specialized paths instead of one reusable Wgrad op
- harder to validate and maintain
- dgrad still needs an FP8 grad payload unless the fusion grows much larger
- less useful outside this exact MoE implementation

This is more of a later optimization than a clean first replacement.

### 5. Chunked dequant + existing BF16 grouped Wgrad

Another middle ground is to avoid global BF16 materialization while still using
FBGEMM's existing BF16 grouped Wgrad:

```text
for each chunk of tokens per expert:
  dequantize A_q and dY_q into compact BF16 scratch
  call bf16bf16bf16_grouped_wgrad(..., output_accum=True)
```

This does not remove DQ work, but it can:

- cap BF16 scratch memory
- use an already tuned BF16 Wgrad kernel
- avoid capacity-sized BF16 mirror buffers
- accumulate into FP32 output like FBGEMM's existing Wgrad op

Pros:

- much less kernel engineering than a natural MXFP8 Wgrad mainloop
- bounded memory
- good reference/performance baseline for the custom kernel

Cons:

- still performs DQ for all operands
- likely adds multiple launches and packing/dequant kernels
- may be slower than current global DQ if chunking is too fine
- implementation is awkward for jagged per-expert chunks

This is useful as a fallback or baseline, not the final speed path.

### 6. One-sided FP8 Wgrad kernels

If dual-format payloads or BF16 activation saves make one operand available as
BF16, a smaller custom kernel could handle only one FP8 operand:

```text
MXFP8 A  x BF16 dY -> BF16/FP32 dW
BF16 A   x MXFP8 dY -> BF16/FP32 dW
```

This may be easier than a full `MXFP8 x MXFP8` natural-layout Wgrad kernel,
especially if the hard scale-layout problem only applies to one operand.

Pros:

- removes one global DQ while avoiding full two-sided MXFP8 complexity
- pairs well with dual-format grad payloads
- can be staged before the final kernel

Cons:

- still custom kernel work
- may leave performance on the table
- may need two variants depending on which operand is BF16

This is a reasonable staged plan if full MX8xMX8 Wgrad is too much at once.

### 7. Change the parallel algorithm

In principle, Wgrad could be computed on token-owner ranks before or after a
different backward communication pattern, then reduced to expert-owner ranks.
That would let some operands stay in their original BF16 form.

For this MoE path, that looks unattractive:

- expert weights and expert Wgrad are naturally owned by expert-parallel ranks
- routed tokens and gradients cross ranks in different directions
- reducing full expert weight gradients can be much larger than moving
  activation/gradient payloads
- it complicates optimizer ownership and sharding

This is probably not the right lever unless the whole EP algorithm is being
redesigned.

### Historical Wgrad Staging Ideas

These ideas were considered before deciding to keep Wgrad on the BF16 fallback.
They are not the current action plan, but they are useful context if the Wgrad
cost becomes the dominant blocker again:

1. Add optional `hp_bf16` to `OlmoMXFP8Tensor`.
2. Make combine backward and SwiGLU backward return dual-format payloads.
3. Update grouped-mm backward Wgrad fallback to use `hp_bf16` for `grad_out`
   when present.
4. Add optional BF16 save for down-projection LHS from SwiGLU forward.
5. Benchmark four variants:

   ```text
   baseline current FP8 Wgrad fallback
   dual-format grad_out only
   dual-format grad_out + down LHS BF16 save
   dual-format grad_out + down/up LHS BF16 saves under checkpointing
   ```

6. Use the result to decide whether revisiting a native Wgrad kernel is worth
   the complexity.

Expected outcome:

- dual-format grad payload should remove about one side of the current DQ cost
- down LHS BF16 save may remove most down-Wgrad DQ with tolerable memory
- up/gate may still need either a custom kernel or a more careful BF16 dispatch
  save design
- a full custom Wgrad kernel would remove DQ without paying forward activation
  memory, but this is not the current plan

Possible implementation routes:

1. CUTLASS block-scaled grouped GEMM with custom scale layout.
   This is best if `InternalLayoutSFA/SFB` or a custom CuTe layout can map
   `A_scale[m, k_block]` and `dY_scale[m, n_block]` into the Wgrad mainloop
   without physically transposing/requantizing.

2. CUTLASS/CuTe custom grouped Wgrad mainloop.
   Keep FBGEMM's grouped Wgrad launch/tuning/output structure, but implement a
   mainloop that loads natural q/scales, applies scales inside the kernel, and
   accumulates into FP32.

3. Fused local dequant + BF16 tensor-core Wgrad.
   This would still avoid global BF16 materialization. The kernel would load
   FP8 q/scales, dequantize tiles into registers/shared memory, and use BF16
   MMA for accumulation. This may be slower than a native block-scaled MMA path
   but could still remove the current standalone DQ kernels and large BF16
   scratch traffic.

4. Raw CUDA/Triton custom kernel.
   This is the fallback if CUTLASS cannot express the layout. It is less
   attractive because FBGEMM/CUTLASS already have grouped scheduling, tile
   manifests, autotuning hooks, and SM100 block-scaled machinery.

## Proposed New Op Placement

Either OLMo's local CUDA extension or an FBGEMM-style extension would work.
Given the needed pieces, the cleanest implementation shape is FBGEMM-style:

```text
mx8mx8bf16_grouped_wgrad.cu
mx8mx8bf16_grouped_wgrad_common.cuh
mx8mx8bf16_grouped_wgrad_manifest.cuh
```

Prototype schema:

```cpp
m.def(
  "mx8mx8bf16_grouped_wgrad("
  "Tensor A_q, Tensor dY_q, "
  "Tensor A_scale, Tensor dY_scale, "
  "Tensor offs, "
  "Tensor(a!)? output=None, "
  "bool output_accum=False, "
  "int? num_sms=None"
  ") -> Tensor");
```

Validation:

```text
A_q.dtype      == float8_e4m3fn
dY_q.dtype     == float8_e4m3fn
A_scale.dtype  == float8_e8m0fnu
dY_scale.dtype == float8_e8m0fnu
offs.dtype     == int32, or M_sizes.dtype == int64 if using FBGEMM convention
A_q.shape      == [total_M, K]
dY_q.shape     == [total_M, N]
A_scale.shape  == [total_M, ceil_div(K, 32)]
dY_scale.shape == [total_M, ceil_div(N, 32)]
output.shape   == [G, K, N]
```

If the implementation internally wants `M_sizes`, the wrapper can accept
`M_sizes` directly or launch a tiny device kernel to derive it from `offs`.

## OLMo Integration Point

Current wrapper:

```text
/workspace/OLMo-core/src/olmo_core/kernels/scaled_grouped_mm.py
```

Current backward branch:

```python
if ctx.needs_input_grad[1]:
    ...
    grad_b = F.grouped_mm(
        grad_out_compute.transpose(-2, -1),
        mat_a,
        offs=offs,
    ).transpose(-2, -1)
```

Target branch:

```python
if ctx.needs_input_grad[1] and have_mxfp8_a and have_mxfp8_grad_out:
    grad_b = torch.ops.olmo.mx8mx8bf16_grouped_wgrad(
        a_q,
        grad_out_q,
        a_scales,
        grad_out_scales,
        offs,
        output=None,
        output_accum=False,
    )
else:
    fallback_to_bf16_grouped_mm()
```

Once the custom Wgrad exists, OLMo should remove or disable the 2D/2D Wgrad
experiment and stop saving transposed q/scales for Wgrad.

## Interaction With Rowwise EP Buffers

The current rowwise FP8 EP no-TBO path already allocates q/scales symmetric
buffers for:

```text
dispatch_out_rowwise_fp8_q
dispatch_out_rowwise_fp8_scales
combine_in_rowwise_fp8_q
combine_in_rowwise_fp8_scales
```

The custom Wgrad op should consume these natural buffers directly. It should not
require restoring the old capacity-sized BF16 `dispatch_out` or `combine_in`
mirror buffers.

Specialized padded rowwise+FP8 dispatch/combine is still useful for performance
and simpler addressing, but it should not be a correctness requirement for the
Wgrad kernel. The public kernel contract should tolerate arbitrary group sizes
and apply internal masking/padding as needed.

## Correctness Tests

Reference implementation:

```python
def ref_wgrad(a_q, dy_q, a_scale, dy_scale, offs):
    a = dequantize_rows_from_mxfp8(a_q, a_scale)
    dy = dequantize_rows_from_mxfp8(dy_q, dy_scale)
    outs = []
    start = 0
    for end in offs.tolist():
        outs.append(a[start:end].T @ dy[start:end])
        start = end
    return torch.stack(outs, dim=0).to(torch.bfloat16)
```

Test cases:

- one expert
- many experts
- zero-token experts
- uneven `M_e`
- `M_e` not divisible by 32
- small K/N
- realistic K/N multiples of 32
- output BF16
- optional output FP32 accumulation
- preallocated output tensor
- non-default CUDA stream
- compile/eager compatibility through the Python wrapper

Numerical tolerance should be defined against the dequantize-then-BF16-grouped
reference first. A stricter FP32 reference can be added to measure quality.

## Performance Targets

Minimum success:

- remove the two standalone global dequant kernels from Wgrad backward
- avoid materializing `[total_M, K]` and `[total_M, N]` BF16 tensors globally
- beat current FP8 Wgrad fallback in end-to-end MoE backward

Better target:

- be competitive with BF16 grouped Wgrad despite reading FP8 q/scales
- exploit SM100 MXFP8/block-scaled hardware if CUTLASS can represent the
  natural scale layout
- handle skewed expert token counts without pathological load imbalance

Profiling markers to watch:

- `_ScaledGroupedMMQFunctionBackward`
- standalone MXFP8 dequant kernels should disappear from Wgrad
- Wgrad kernel time versus FBGEMM `bf16bf16bf16_grouped_wgrad`
- memory bandwidth from q/scales versus current BF16 materialization path

## Questions For Kernel Experts

1. Can CUTLASS SM100 `OpClassBlockScaledTensorOp` express the natural Wgrad
   scale layout:

   ```text
   A_scale[m, k // 32]
   dY_scale[m, n // 32]
   out[k, n] = sum_m A[m, k] * dY[m, n]
   ```

   without physically producing `A.T`/`dY.T` q/scales?

2. If yes, what CUTLASS/CuTe scale layouts or iterators are needed?

3. If no, is the right implementation a custom CUTLASS mainloop that loads
   q/scales naturally and dequantizes inside the tile?

4. Is there a native Blackwell MMA mode that can consume scale factors indexed
   this way, or does MXFP8 tensor-core usage fundamentally require scales along
   the logical contraction dimension?

5. Should the kernel output BF16 only, or support FP32 `output_accum` like
   FBGEMM's existing BF16 Wgrad op?

6. What group scheduler should be used for skewed `M_e` distributions common in
   MoE routing?

7. Is it better to upstream this into FBGEMM as
   `mx8mx8bf16_grouped_wgrad`, or keep it as an OLMo-specific extension until
   the interface stabilizes?

## Bottom Line

FBGEMM/CUTLASS do not appear to already have the exact natural-layout MXFP8
grouped Wgrad op described in this note. They do have the two pieces such an
effort would build from:

- MXFP8 grouped forward GEMM with SM100 block-scaled CUTLASS machinery
- BF16/FP16 grouped Wgrad with the right grouped problem/output structure

The active OLMo plan is still to use two global DQ kernels plus BF16 grouped-mm
for Wgrad. If this note is reopened later, the clean native-kernel target would
consume natural rowwise MXFP8 q/scales and emit `[G, K, N]` BF16/FP32 gradients,
without transposed q/scales or per-expert token-count divisibility requirements
in the public contract.
