import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_partial(
    x_ptr,
    t_ptr,
    part_ptr,
    rows_per_prog,
    ROWS,
    COLS,
    COL_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row0 = pid * rows_per_prog
    total = 0.0
    for rr in range(rows_per_prog):
        r = row0 + rr
        for c0 in tl.range(0, COLS, COL_BLOCK):
            cols = c0 + tl.arange(0, COL_BLOCK)
            c_mask = cols < COLS
            offs = r * COLS + cols
            xv = tl.load(x_ptr + offs, mask=c_mask)
            tv = tl.load(t_ptr + offs, mask=c_mask)
            d = tl.abs(-xv - tv)
            d = tl.where(c_mask, d, 0.0)
            total += tl.sum(d, axis=0)
    tl.store(part_ptr + pid, total)


@triton.jit
def _combine(part_ptr, out_ptr, n_partial, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < n_partial
    vals = tl.load(part_ptr + offs, mask=m, other=0.0)
    total = tl.sum(vals, axis=0)
    mean = total / N
    tl.store(out_ptr, mean)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        dev = x.device
        x = x.contiguous()
        target = target.contiguous()

        if x.dim() == 1:
            ROWS, COLS = 1, x.shape[0]
        else:
            ROWS, COLS = x.shape[0], x.shape[1]
        total = ROWS * COLS

        ROW_BLOCK = 64
        COL_BLOCK = 64

        rows_per_prog = max(1, ROWS // ROW_BLOCK)
        n_partial = (ROWS + rows_per_prog - 1) // rows_per_prog
        part = torch.empty(n_partial, dtype=torch.float32, device=dev)
        _neg_l1_partial[(n_partial,)](
            x, target, part, rows_per_prog, ROWS, COLS,
            COL_BLOCK=COL_BLOCK,
        )

        out = torch.empty(1, dtype=torch.float32, device=dev)
        CBLOCK = 128
        while n_partial > CBLOCK:
            CBLOCK *= 2
        _combine[(1,)](part, out, n_partial, total, BLOCK=CBLOCK)
        return out
