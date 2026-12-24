import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_v2(X, OUT, NUM_ROWS, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # X shape: [B, 3, H, W], OUT same shape
    # NUM_ROWS = B * H
    # Each row r: b = r // H, h = r % H
    # x[b, c, h, w] at address: (b * 3 + c) * H * W + h * W + w
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    HW = H * W
    rows_per_prog = NUM_ROWS // num_progs
    start_row = pid * rows_per_prog
    end_row = start_row + rows_per_prog
    if pid == num_progs - 1:
        end_row = NUM_ROWS

    for r0 in range(start_row, end_row, BLOCK_H):
        rows = r0 + tl.arange(0, BLOCK_H)
        mask = rows < end_row
        b = rows // H
        h = rows % H
        addr_base = (b * 3) * HW + h * W
        for w0 in range(0, W, BLOCK_W):
            cols = w0 + tl.arange(0, BLOCK_W)
            addr = addr_base[:, None] + cols[None, :]
            x0 = tl.load(X + addr, mask=mask[:, None], other=0)
            x1 = tl.load(X + addr + HW, mask=mask[:, None], other=0)
            x2 = tl.load(X + addr + 2 * HW, mask=mask[:, None], other=0)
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
            tl.store(OUT + addr, s0 / sm, mask=mask[:, None])
            tl.store(OUT + addr + HW, s1 / sm, mask=mask[:, None])
            tl.store(OUT + addr + 2 * HW, s2 / sm, mask=mask[:, None])


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        num_rows = B * H
        BLOCK_H = 32
        BLOCK_W = 256
        grid = (256,)
        _tanh_softmax_v2[grid](x, out, num_rows, H, W, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
