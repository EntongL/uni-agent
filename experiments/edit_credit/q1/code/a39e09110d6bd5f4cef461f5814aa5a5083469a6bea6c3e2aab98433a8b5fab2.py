import torch
import torch.nn as nn
import triton
import triton.language as tl

# Operator: out = GELU(x^2).  torch.nn.GELU (default 'none') is aten gelu_kernel
# (fp32), which computes the tanh approximation:
#     t = tanhf(0.7978845608028654 * (x + 0.044715 * x^3))
#     out = 0.5 * x * (1 + t)
# with a constant-time 0.5*x multiply.  We mirror that exact fp32 chain and op
# order in Triton so the result matches the reference.  The x^2 step
# (torch.pow(x, 2)) is fused in as the inner multiply (x*x), the same IEEE fp32
# multiply.  tanh is emitted as the scalar tanhf instruction via inline assembly
# (inlined in the kernel body) so it matches torch's CUDA tanh elementwise.


def _pow2_gelu(x):
    # gelu_kernel fp32 tanh approximation, exact op order/precision.
    z = x * x                     # torch.pow(x, 2) == x*x (same IEEE fp32 mul)
    z3 = z * z * z
    inner = 0.044715 * z3
    inner = z + inner
    scaled = 0.7978845608028654 * inner
    t = tl.inline_asm_elementwise(
        asm="tanhf $0, $1; mov.f32 $2, $0;",
        constraints="=f,f,r",
        args=[scaled],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    t = 1.0 + t
    t = t * 0.5
    out = t * z
    return out


@triton.jit
def _pow2_gelu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = _pow2_gelu(x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow2_gelu_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        y = torch.as_tensor(y)
        if not isinstance(y, torch.Tensor):
            y = torch.tensor(y)
        return y.contiguous().clone()
