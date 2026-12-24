import torch
import triton
import triton.language as tl


@triton.jit
def _div_isnan_kernel(x_ptr, out_ptr, div_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = x / div_value
    is_nan = tl.isnan(y)
    tl.store(out_ptr + offs, is_nan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, div_value):
        super().__init__()
        self.div_value = float(div_value)

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.bool)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _div_isnan_kernel[grid](x, out, self.div_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
