import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_acos_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)

    # log2(x) = log(x) / ln(2)
    y = tl.log(x) * 1.4426950408889634

    # acos(y) via minimax polynomial on t = sqrt((1 - y) / 2), t in [0, 1]
    # acos(y) = 2 * (t + t^3 * P(t^2)), P minimax on [0,1]
    t2 = (1.0 - y) * 0.5
    t = tl.sqrt(t2)
    p = -0.0001984087439592551
    p = p * t2 + 0.006141551896851278
    p = p * t2 - 0.10844717712237582
    p = p * t2 + 1.5707288028543886
    y = 2.0 * (t + t * t2 * p)

    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_acos_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
