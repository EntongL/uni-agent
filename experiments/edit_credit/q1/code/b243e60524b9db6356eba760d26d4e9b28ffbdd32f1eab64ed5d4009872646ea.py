import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_mul_kernel(x_ptr, out_ptr, n, factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.where(tl.isnan(x), 1.0, 0.0) * factor
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, multiplication_factor):
        super().__init__()
        self.multiplication_factor = multiplication_factor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _isnan_mul_kernel[grid](
            x, out, n, self.multiplication_factor, BLOCK=BLOCK
        )
        return out
