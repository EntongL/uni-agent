import torch
import triton
import triton.language as tl


@triton.jit
def _eq_pow_kernel(x_ptr, y_ptr, out_ptr, n_elements, power_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    eq = tl.where(x == y, 1.0, 0.0)
    result = tl.math.exp2(tl.math.log2(eq) * power_value)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_value):
        super().__init__()
        self.power_value = power_value

    def forward(self, x, y):
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _eq_pow_kernel[grid](
            x, y, out, n_elements, self.power_value, BLOCK=BLOCK
        )
        return out
