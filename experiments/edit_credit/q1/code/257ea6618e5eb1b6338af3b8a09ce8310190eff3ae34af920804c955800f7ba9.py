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
    result = tl.math.powf(eq, power_value)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_value):
        super().__init__()
        self.power_value = power_value

    def forward(self, x, y):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _eq_pow_kernel[grid](
            x, y, out, n, self.power_value, BLOCK=BLOCK,
        )
        return out
