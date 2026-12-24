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
    # pow(eq, power_value) computed via exp(power_value * log(eq))
    # eq is 0 or 1; guard log(0) by clamping to a tiny positive value
    safe = tl.maximum(eq, 1e-30)
    out = tl.exp(power_value * tl.log(safe))
    # where eq == 0, result must be 0
    out = tl.where(eq == 0, 0.0, out)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_value):
        super().__init__()
        self.power_value = power_value

    def forward(self, x, y):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        grid = (1,)
        _eq_pow_kernel[grid](x, y, out, n, self.power_value, BLOCK=BLOCK)
        return out
