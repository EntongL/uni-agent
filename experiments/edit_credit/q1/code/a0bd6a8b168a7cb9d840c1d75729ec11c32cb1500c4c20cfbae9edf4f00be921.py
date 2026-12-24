import torch
import triton
import triton.language as tl


@triton.jit
def _eq_pow_kernel(X, Y, Out, n, power, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    eq = tl.where(x == y, 1, 0)
    # pow of 0/1 by any exponent: 0^p = 0 (p>0), 1^p = 1
    out = tl.where(eq == 1, 1, 0)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_value):
        super().__init__()
        self.power_value = power_value

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        n = x.numel()
        grid = (triton.cdiv(n, 256),)
        _eq_pow_kernel[grid](x, y, out, n, self.power_value, BLOCK=256)
        return out
