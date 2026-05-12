# PyTorch FP8 Autograd Status QA

Date: 2026-05-06

Status: snapshot QA note. Recheck upstream PyTorch docs before treating release
status as current.

## Question

What is the status of fp8 support in latest pytorch 2.11 and 2.12?
I wonder in backward pass, can a autograd function directly hands fp8 grads (including the q and scale, so two tensors) to the next autograd function without converting them to bf16 in between?
In bf16 everything is simple because it's just one tensor, but fp8 has q and scale for each tensor, and there's overhead.
---

As of May 6, 2026, the practical answer is:

No — not with vanilla PyTorch autograd as “two tensors for one gradient.” A custom autograd.Function cannot directly hand (fp8_q, scale) as the gradient of a single logical tensor to the previous autograd node. PyTorch autograd’s contract is still fundamentally one gradient tensor per tensor output/input edge. To keep FP8 quantized gradients across a backward boundary, you need to either wrap q + scale as one tensor-like object, make q and scale explicit graph values everywhere, or fuse the relevant backward work so there is no autograd boundary between them.

Status in PyTorch 2.11 and 2.12

PyTorch 2.11 is the current GA/stable release. The 2.11 release announcement says 2.11.0 GA shipped on March 23, 2026, with binaries on PyPI and download.pytorch.org.  ￼

PyTorch 2.12 is not GA yet as of today. The public 2.12 release tracker shows the final RC was produced on May 5, 2026, with release day scheduled for May 13, 2026.  ￼ So for 2.12, the best statement is “final RC / feature-frozen status,” not “released stable.”

In both the 2.11 and 2.12 docs, FP8 dtypes exist in core PyTorch, including torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e4m3fnuz, torch.float8_e5m2fnuz, and torch.float8_e8m0fnu. But PyTorch documents these as shell dtypes: specialized dtypes with limited op/backend support. Creation and view-like ops are generally supported, while ops that inspect values — including casts and matrix multiplication — are supported case by case.  ￼

So the core PyTorch status is roughly:

FP8 dtype support: yes.
General-purpose FP8 tensor algebra: no.
First-class “scaled FP8 tensor = q + scale” autograd edge: no.

PyTorch 2.11 does include incremental FP8-related improvements, especially around compiler/kernel paths. The 2.11 release notes mention stable ABI support for newer low-precision dtypes, Blackwell-related _scaled_mm changes, CUTLASS codegen support for mixed FP8 matmul such as e4m3fn × e5m2, and FP8 quantized convolution performance work on x86.  ￼ But those are kernel/compiler/backend improvements, not a change to autograd’s gradient representation model.

Where FP8 training support really lives today

For training, the more relevant stack is TorchAO, not plain torch.float8_* tensors alone.

TorchAO’s quantized training docs describe FP8 training by quantizing the matrix multiplies in forward and backward. Their pseudocode is essentially:

# normal bf16 training
output_bf16      = input_bf16 @ weight_bf16.T
grad_input_bf16  = grad_output_bf16 @ weight_bf16
grad_weight_bf16 = input_bf16.T @ grad_output_bf16
# float8 training recipe
output_bf16      = to_fp8(input_bf16) @ to_fp8(weight_bf16.T)
grad_input_bf16  = to_fp8(grad_output_bf16) @ to_fp8(weight_bf16)
grad_weight_bf16 = to_fp8(input_bf16.T) @ to_fp8(grad_output_bf16)

The key point: the matmuls are FP8, but the logical activations and gradients remain bf16 at the autograd boundaries in the documented recipe. TorchAO lists torchao.float8 as stable for rowwise FP8 training of nn.Linear, while MXFP8 and grouped GEMM support are more prototype/on-the-way-to-stable depending on the workflow.  ￼

TorchAO also explicitly represents quantized tensors using tensor subclasses that carry low-precision tensor data plus metadata such as scale. Its docs describe a Float8Tensor where the raw quantized tensor and scale can be extracted as t.qdata and t.scale.  ￼ That is important because it is the cleanest way to make q + scale behave like one tensor-like value to PyTorch dispatch/autograd.

Why vanilla autograd cannot pass (q, scale) as one gradient

For a custom torch.autograd.Function, PyTorch’s API says:

The backward() receives one gradient argument for each output of forward(), and it returns one gradient value for each input of forward(). Non-tensor or non-gradient inputs get None.  ￼

That means this is not valid as the gradient of one logical tensor input:

def backward(ctx, grad_y):
    grad_x_q, grad_x_scale = quantize_to_fp8(grad_y)
    return grad_x_q, grad_x_scale   # wrong if forward had only one tensor input x

Autograd will interpret those two returned tensors as gradients for two different forward inputs, not as “one FP8 gradient represented by q and scale.”

So for a forward like:

y = MyFn.apply(x)

backward() for MyFn must return something logically corresponding to grad_x. In vanilla PyTorch, that is one object, normally one Tensor.

This is the core mismatch you identified: bf16 is one tensor; scaled FP8 is really a tensor plus metadata. Native autograd edges do not have a built-in “gradient payload = multiple tensors plus metadata” abstraction.

What is possible

There are four realistic patterns.

1. Return bf16/fp32 gradients at autograd boundaries

This is what most current recipes do. Use FP8 inside the backward matmuls, but return bf16 gradients to the rest of autograd.

That looks like:

def backward(ctx, grad_out_bf16):
    grad_out_q, grad_out_scale = quantize_to_fp8(grad_out_bf16)
    grad_x_bf16 = fp8_scaled_mm(
        grad_out_q,
        weight_q,
        grad_out_scale,
        weight_scale,
    )
    return grad_x_bf16

This has the overhead you are worried about: quantize, compute scale, maybe dequantize or produce bf16 outputs. TorchAO’s docs explicitly call out that speedups require the FP8 GEMM savings to exceed the max-abs/casting overhead, and that small shapes may lose because the overhead dominates.  ￼

2. Make the autograd edge itself a raw FP8 tensor

A custom function can return a tensor with dtype such as torch.float8_e4m3fn, and a previous custom function could receive a raw FP8 gradient on an FP8-valued edge.

But this only gives you the q tensor. It does not solve the scale problem, because the scale is not part of torch.float8_e4m3fn itself. PyTorch’s own FP8 training discussion frames practical FP8 matmul as “cast tensors to FP8 and pass scales separately” to a scaled matmul primitive.  ￼

So this is rarely enough for scaled FP8 training.

3. Use a tensor subclass that carries q + scale

This is the most natural answer to your exact question.

Instead of trying to pass two tensors through one autograd edge, define one tensor-like object:

Float8Tensor {
    q:     torch.float8_e4m3fn tensor
    scale: bf16/fp32 tensor
}

Then autograd sees one logical tensor-like value, while your dispatch implementation can access both q and scale.

This is the direction TorchAO uses. Its docs describe quantized tensor subclasses as the mechanism for coupling tensor data with metadata such as scale and zero point, and Float8Tensor exposes raw qdata plus scale internally.  ￼

The catch is that this is not just a simple autograd.Function.backward trick. You need tensor subclass dispatch support, kernel coverage, and often torch.compile compatibility. It can work, but it is a framework-level integration, not something vanilla autograd gives you automatically.

4. Make q and scale explicit graph edges

You can design your functions so the forward and backward graph explicitly passes two tensors everywhere:

q, scale = QuantizeFn.apply(x)
y = Fp8ConsumerFn.apply(q, scale)

Then the backward signatures also line up with two tensor inputs/outputs.

This avoids pretending that (q, scale) is one gradient. But it means every adjacent op must understand that representation. It will not plug cleanly into ordinary nn.Linear, standard optimizers, or arbitrary PyTorch modules unless you wrap or rewrite them. Also, scales are usually metadata, not meaningful differentiable values, so you may need to detach them or mark them non-differentiable where appropriate.

The practical recommendation

For today’s PyTorch 2.11 / 2.12-RC world, I would not expect a generic custom autograd.Function to pass scaled FP8 gradients upstream as (q, scale) without bf16 materialization. The autograd API does not represent one tensor’s gradient as a pair of tensors.

The best practical designs are:

For model training: use TorchAO FP8 training recipes and accept bf16 autograd boundaries while FP8 is used inside the GEMMs.

For reducing overhead inside one backward: fuse the backward region or write a custom op so grad_output is quantized once and reused for both grad_input and grad_weight.

For true q+scale propagation across boundaries: use a tensor subclass representation like TorchAO’s Float8Tensor, or build an explicit two-edge graph representation where every participating op understands (q, scale).

So your intuition is right: FP8 is not “just another dtype” in training the way bf16 is. Raw FP8 dtype exists, but practical scaled FP8 training is a representation plus scale-management problem, and PyTorch autograd still treats gradients as one tensor-like object per edge.
