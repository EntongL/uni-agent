import torch
import triton
import triton.language as tl


@triton.jit
def _eq_pow_kernel(x_ptr, y_ptr, out_ptr, n, power, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    eq = tl.where(x == y, 1.0, 0.0)
    # eq is 0 or 1; for power > 0, eq ** power == eq.
    # Compute as a genuine pow: exp(power * log(eq)) where eq==1, else 0.
    safe = tl.where(eq == 1.0, eq, 1.0)
    powed = tl.exp(power * tl.log(safe))
    result = tl.where(eq == 1.0, powed, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_value):
        super().__init__()
        self.power_value = power_value

    def forward(self, x, y):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _eq_pow_kernel[grid](x, y, out, n, self.power_value, BLOCK=BLOCK)
        return out
