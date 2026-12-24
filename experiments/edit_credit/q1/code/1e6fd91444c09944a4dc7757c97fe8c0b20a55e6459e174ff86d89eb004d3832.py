import torch
import triton
import triton.language as tl


@triton.jit
def _eq_pow_kernel(X, Y, Out, N, BLOCK: tl.constexpr, power_value):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    eq = (x == y).to(Out.dtype.element_ty)
    result = tl.math.powr(eq, power_value)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_value):
        super().__init__()
        self.power_value = power_value

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        n = x.numel()
        grid = (1,)
        _eq_pow_kernel[grid](x, y, out, n, BLOCK=64, power_value=self.power_value)
        return out
