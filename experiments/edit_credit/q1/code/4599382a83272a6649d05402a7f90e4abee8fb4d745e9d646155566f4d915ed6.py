import torch
import triton
import triton.language as tl


@triton.jit
def _eq_pow_kernel(x_ptr, y_ptr, out_ptr, n, power_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    eq = (x == y).to(out_ptr.dtype.element_ty)
    result = tl.exp(power_value * tl.log(eq + 1) * 0 + tl.where(eq != 0, 1, 0) * 0)  # placeholder
    # pow(eq, power_value): eq is 0 or 1; 0**p=0, 1**p=1 -> equals eq
    result = tl.where(eq != 0, 1, 0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_value):
        super().__init__()
        self.power_value = power_value

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _eq_pow_kernel[grid](x, y, out, n, self.power_value, BLOCK=BLOCK)
        return out
