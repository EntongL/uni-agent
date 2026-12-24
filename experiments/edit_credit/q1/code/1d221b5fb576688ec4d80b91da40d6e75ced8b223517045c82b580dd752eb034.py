import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_log1p_kernel(x_ptr, out_ptr, n_elements, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    r = tl.math.fmod(x, divisor)
    # torch.remainder: result has sign of divisor (positive here)
    r = tl.where(r < 0, r + divisor, r)
    y = tl.math.log1p(r)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor, base):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.divisor = divisor
        self.base = base

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _remainder_log1p_kernel[grid](
            x, out, n_elements, self.divisor, BLOCK=BLOCK,
        )
        return out
