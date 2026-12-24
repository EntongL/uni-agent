import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan2num_kernel(X, Out, C, H, W, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (C * H)
    rem = pid % (C * H)
    c = rem // H
    h = rem % H

    out_base = b * C * H * W + c * H * W + h * W
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W

    # sum over channels cc (dim=1), keepdim -> same (b,1,h,w) value for each c
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for cc in range(C):
        x = tl.load(X + b * C * H * W + cc * H * W + h * W + offs,
                    mask=mask, other=0.0)
        acc += x

    # nan_to_num: nan -> 0, +inf -> +max, -inf -> -max
    fmax = 3.4028234663852886e38
    finite = acc * acc != fmax
    pos_inf = (acc > 0) & (finite == 0)
    neg_inf = (acc < 0) & (finite == 0)
    acc = tl.where(pos_inf, fmax, acc)
    acc = tl.where(neg_inf, -fmax, acc)
    acc = tl.where((finite | pos_inf | neg_inf) == 1, acc, 0.0)

    # store to the (b,c,h,w) slot; value is channel-independent
    tl.store(Out + out_base + offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        BLOCK_W = 1
        while BLOCK_W < W:
            BLOCK_W *= 2
        _sum_nan2num_kernel[(B * C * H,)](
            x, out, C, H, W, BLOCK_W=BLOCK_W,
        )
        return out
