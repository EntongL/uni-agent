import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    HW,
    ROWS,
    BLOCK_C: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C

    start = pid * ROWS_PER_PROG
    for r in range(start, min(start + ROWS_PER_PROG, ROWS)):
        b = r // HW
        rem = r % HW
        h = rem // W
        w = rem % W
        base = b * C * H * W + h * W + w

        vals = tl.load(x_ptr + base + offs * (H * W), mask=mask)
        # stable tanh: tanh(x) = sign(x) * (1 - 2/(e^{2|x|}+1))
        ax = tl.abs(vals)
        e = tl.exp(2.0 * ax)
        pos = 1.0 - 2.0 / (e + 1.0)
        vals = tl.where(vals >= 0, pos, -pos)

        m = tl.max(vals, 0)
        ex = tl.exp(vals - m)
        ex = tl.where(mask, ex, 0.0)
        s = tl.sum(ex, 0)
        out = ex / s

        tl.store(out_ptr + base + offs * (H * W), out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        HW = H * W
        ROWS = B * HW
        BLOCK_C = triton.next_power_of_2(C)

        # keep grid <= 65535 programs
        MAX_GRID = 32768
        if ROWS <= MAX_GRID:
            grid = (ROWS,)
            rows_per_prog = 1
        else:
            grid = (MAX_GRID,)
            rows_per_prog = (ROWS + MAX_GRID - 1) // MAX_GRID

        _tanh_softmax_kernel[grid](
            x, out, B, C, H, W, HW, ROWS,
            BLOCK_C=BLOCK_C, ROWS_PER_PROG=rows_per_prog,
        )
        return out
