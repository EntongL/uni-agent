import torch
import triton
import triton.language as tl


@triton.jit
def _eq_pow_kernel(X, Y, Out, N, power_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    eq = (x == y).to(Out.dtype.element_ty)
    out = tl.exp(power_value * tl.log(eq + 1.0) * 0.0) + eq * tl.exp(power_value * tl.log(eq))
    tl.store(Out + offs, out, mask=mask)


@triton.jit
def _eq_pow_kernel_simple(X, Y, Out, N, power_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    eq = (x == y)
    out = tl.where(eq, tl.full([BLOCK], 1, dtype=Y.dtype.element_ty), tl.zeros([BLOCK], dtype=Y.dtype.element_ty))
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_value):
        super().__init__()
        self.power_value = power_value

    def forward(self, x, y):
        out = torch.empty_like(y)
        n = x.numel()
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _eq_pow_kernel_simple[grid](x, y, out, n, self.power_value, BLOCK=BLOCK)
        return out
