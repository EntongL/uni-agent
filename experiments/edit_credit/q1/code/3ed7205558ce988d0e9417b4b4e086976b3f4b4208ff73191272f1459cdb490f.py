import torch
import triton
import triton.language as tl


@triton.jit
def _eq_pow_kernel(X, Y, Out, N, power_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0)
    y = tl.load(Y + offs, mask=mask, other=0)
    eq = (x == y).to(tl.float32)
    result = tl.math.powr(eq, power_value)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_value):
        super().__init__()
        self.power_value = power_value

    def forward(self, x, y):
        out = torch.empty_like(x, dtype=torch.float32)
        n = x.numel()
        block = 256
        grid = ((n + block - 1) // block,)
        _eq_pow_kernel[grid](x, y, out, n, self.power_value, BLOCK=block)
        return out
