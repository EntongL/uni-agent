import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(X, Y,
                         W, H,
                         C: tl.constexpr,
                         BLK: tl.constexpr):
    pid0 = tl.program_id(0)   # b
    pid1 = tl.program_id(1)   # h
    pid2 = tl.program_id(2)   # w tile
    offs_w = pid2 * BLK + tl.arange(0, BLK)
    mask = offs_w < W
    base = X + pid0 * C * H * W
    ybase = Y + pid0 * C * H * W + pid1 * W
    for c in tl.static_range(C):
        x_c = tl.load(base + (c * H * W + pid1 * W + offs_w), mask=mask, other=float('inf'))
        for c2 in tl.static_range(C):
            x_c2 = tl.load(base + (c2 * H * W + pid1 * W + offs_w), mask=mask, other=float('inf'))
            rank = tl.sum((x_c2 < x_c).to(tl.int32), 0)
            tl.store(ybase + c * H * W + offs_w, rank, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        b, c, h, w = x.shape
        y = torch.empty((b, c, h, w), dtype=x.dtype, device=x.device)
        BLK = 256
        grid = (b, h, triton.cdiv(w, BLK))
        _argsort_dim1_kernel[grid](x, y, w, h, C=c, BLK=BLK)
        return y.flatten()
