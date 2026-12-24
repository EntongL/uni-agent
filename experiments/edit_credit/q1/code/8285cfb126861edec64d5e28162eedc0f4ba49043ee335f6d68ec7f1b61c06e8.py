import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_triu_kernel(
    X, OUT,
    H, W,              # ints
    ROW_BLOCK_I: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_row = tl.program_id(0)   # over row-blocks spanning flattened (b,c,i) rows [0, B*C*H)
    pid_ct  = tl.program_id(1)   # over column tiles

    i_base = pid_row * ROW_BLOCK_I          # start global row r in [0, B*C*H)

    offs_j = pid_ct * BLOCK_W + tl.arange(0, BLOCK_W)
    mask_j = offs_j < W

    for lr in tl.range(ROW_BLOCK_I):
        r = i_base + lr
        cH = r // H                          # (b*C + c)
        i = r % H
        base = cH * (H * W) + i * W
        offs = base + offs_j

        vals = tl.load(X + offs, mask=mask_j, other=0.0)
        vals = tl.maximum(tl.minimum(vals, 6.0), 0.0)
        keep = offs_j > i
        vals = tl.where(keep, vals, 0.0)
        tl.store(OUT + offs, vals, mask=mask_j)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)

        ROW_BLOCK_I = 1
        BLOCK_W = 256
        n_rows = B * C * H
        col_tiles = triton.cdiv(W, BLOCK_W)

        grid = (n_rows // ROW_BLOCK_I, col_tiles)
        _relu6_triu_kernel[grid](
            x, out,
            H, W,
            ROW_BLOCK_I, BLOCK_W,
        )
        return out
