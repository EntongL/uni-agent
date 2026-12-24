import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Y, N, H, TOTAL, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    npg = tl.num_programs(0)
    for i in range(0, TOTAL, BLOCK_SIZE * npg):
        offs = base + i + tl.arange(0, BLOCK_SIZE)
        mask = offs < TOTAL
        out_row = offs // H
        col = offs % H
        a = tl.load(X + out_row * (2 * H) + col, mask=mask, other=0.0)
        b = tl.load(X + out_row * (2 * H) + H + col, mask=mask, other=0.0)
        a = tl.minimum(tl.maximum(a, 0.0), 6.0)
        b = tl.minimum(tl.maximum(b, 0.0), 6.0)
        y = a * tl.sigmoid(b)
        tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 1:
            H = shape[0] // 2
            N = 1
        else:
            H = shape[-1] // 2
            N = int(torch.numel(x)) // (2 * H)
        total = N * H
        y = torch.empty(total, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 8
        GRID = 256
        _relu6_glu_kernel[(GRID,)](x, y, N, H, total, BLOCK_SIZE=BLOCK_SIZE)
        if x.dim() == 1:
            return y.view(H)
        return y.view(shape[:-1] + (H,))
