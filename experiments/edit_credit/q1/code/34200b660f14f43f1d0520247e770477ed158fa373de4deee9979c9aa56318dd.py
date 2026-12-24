import torch
import triton
import triton.language as tl


@triton.jit
def _masked_fill_inf_kernel(X, Y, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    INF_POS = float("inf")
    INF_NEG = -float("inf")
    is_inf = (x == INF_POS) | (x == INF_NEG)
    y = tl.where(is_inf, 0.0, x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        y = torch.empty_like(x)
        if total == 0:
            return y
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _masked_fill_inf_kernel[grid](x, y, total, BLOCK_SIZE=BLOCK_SIZE)
        return y
