import torch
import triton
import triton.language as tl


@triton.jit
def _div_isnan_kernel(x_ptr, out_ptr, div_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    q = x / div_value
    res = tl.math.isnan(q)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, div_value):
        super().__init__()
        self.div_value = div_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _div_isnan_kernel[grid](x, out, self.div_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
