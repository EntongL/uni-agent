import torch
import triton
import triton.language as tl


@triton.jit
def _isinf_masked_fill_kernel(X, Y, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    x = tl.load(X + offs, mask=mask)
    is_inf = tl.isinf(x)
    y = tl.where(is_inf, 0.0, x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        total_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        if total_elements <= 0:
            return y
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _isinf_masked_fill_kernel[grid](x, y, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
