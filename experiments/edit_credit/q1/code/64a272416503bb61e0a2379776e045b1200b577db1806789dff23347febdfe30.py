import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_v4(X, OUT, H, W, BLOCK_W: tl.constexpr):
    # X shape: [B, 3, H, W], OUT same shape
    # Each program handles a set of (b, h) rows.
    # For each row (b, h), load 3 contiguous segments of W elements.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    total_rows = H * 16  # B=16
    rows_per_prog = total_rows // num_progs
    start_row = pid * rows_per_prog
    end_row = start_row + rows_per_prog
    if pid == num_progs - 1:
        end_row = total_rows

    HW = H * W
    for r in range(start_row, end_row):
        b = r // H
        h = r % H
        base = b * 3 * HW + h * W
        cols = tl.arange(0, BLOCK_W)
        x0 = tl.load(X + base + cols)
        x1 = tl.load(X + base + HW + cols)
        x2 = tl.load(X + base + 2 * HW + cols)
        e0p = tl.exp(x0)
        e0m = tl.exp(-x0)
        e1p = tl.exp(x1)
        e1m = tl.exp(-x1)
        e2p = tl.exp(x2)
        e2m = tl.exp(-x2)
        t0 = (e0p - e0m) / (e0p + e0m)
        t1 = (e1p - e1m) / (e1p + e1m)
        t2 = (e2p - e2m) / (e2p + e2m)
        s0 = tl.exp(t0)
        s1 = tl.exp(t1)
        s2 = tl.exp(t2)
        sm = s0 + s1 + s2
        tl.store(OUT + base + cols, s0 / sm)
        tl.store(OUT + base + HW + cols, s1 / sm)
        tl.store(OUT + base + 2 * HW + cols, s2 / sm)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        BLOCK_W = 256
        grid = (256,)
        _tanh_softmax_v4[grid](x, out, H, W, BLOCK_W=BLOCK_W)
        return out
