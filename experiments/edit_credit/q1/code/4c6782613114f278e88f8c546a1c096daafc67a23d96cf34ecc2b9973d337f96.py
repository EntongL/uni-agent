import torch
import triton
import triton.language as tl


@triton.jit
def _isinf_masked_fill_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    is_inf = (x * 0.0) != 0.0
    res = tl.where(is_inf, 0.0, x)
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        if n_elements > 0:
            grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
            _isinf_masked_fill_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
