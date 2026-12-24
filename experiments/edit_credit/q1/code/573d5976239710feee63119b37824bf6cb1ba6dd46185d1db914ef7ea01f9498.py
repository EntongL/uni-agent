import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan2num_kernel(X, Out, C, H, W, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    b = row // W
    w0 = row % W

    base = b * C * H * W + w0
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for c in range(C):
        x = tl.load(X + base + c * W + offs, mask=mask, other=0.0)
        acc += x

    # nan_to_num: nan -> 0, +inf -> +max, -inf -> -max
    fmax = 3.4028234663852886e38
    finite = acc * acc != fmax
    pos_inf = (acc > 0) & (finite == 0)
    neg_inf = (acc < 0) & (finite == 0)
    acc = tl.where(pos_inf, fmax, acc)
    acc = tl.where(neg_inf, -fmax, acc)
    acc = tl.where((finite | pos_inf | neg_inf) == 1, acc, 0.0)

    out_offs = b * W + w0 + offs
    tl.store(Out + out_offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, 1, W), device=x.device, dtype=x.dtype)
        BLOCK_W = 1
        while BLOCK_W < W:
            BLOCK_W *= 2
        _sum_nan2num_kernel[(B * W,)](
            x, out, C, H, W, BLOCK_W=BLOCK_W,
        )
        return out
