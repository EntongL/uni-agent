import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_max_kernel(X, Y, Out,
                                  B, C, R, H, W,
                                  DIM,
                                  BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total = B * C * R * H * W
    npg = tl.num_programs(0)
    offs = pid * BLOCK_SIZE
    while offs < total:
        r = tl.arange(0, BLOCK_SIZE)
        idx = offs + r
        mask = idx < total

        w = idx % W
        h = (idx // W) % H
        rr = (idx // (W * H)) % R
        c = (idx // (W * H * R)) % C
        b = idx // (W * H * R * C)

        if DIM == 0:
            src_idx = c * H * W * R + rr * H * W + h * W + w
            src_val = tl.load(X + src_idx, mask=mask)
        elif DIM == 1:
            src_idx = b * C * H * W + c * H * W + h * W + w
            src_val = tl.load(X + src_idx, mask=mask)
        elif DIM == 2:
            src_idx = b * C * H * W + c * R * W + rr * W + w
            src_val = tl.load(X + src_idx, mask=mask)
        else:
            src_idx = b * C * H * W + c * R * H * W + rr * H * W + h * W
            src_val = tl.load(X + src_idx, mask=mask)

        y_val = tl.load(Y + idx, mask=mask)
        res = tl.maximum(src_val, y_val)
        tl.store(Out + idx, res, mask=mask)
        offs += npg * BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, repeat_times, dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.dim = dim

    def forward(self, x, y):
        R = self.repeat_times
        D = self.dim
        x = x.contiguous()
        y = y.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, C * R, H, W), dtype=x.dtype, device=x.device)
        total = B * C * R * H * W
        BLOCK_SIZE = 256
        NUM_PROGS = 256
        _repeat_interleave_max_kernel[(NUM_PROGS,)](
            x, y, out, B, C, R, H, W, D, BLOCK_SIZE=BLOCK_SIZE)
        return out
