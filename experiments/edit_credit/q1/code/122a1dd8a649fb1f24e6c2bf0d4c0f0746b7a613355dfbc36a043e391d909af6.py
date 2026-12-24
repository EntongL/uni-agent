import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(x_ptr, out_ptr, ROWS, COLS, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    r0 = tl.arange(0, BLOCK_ROWS)
    c0 = tl.arange(0, BLOCK_COLS)
    rmask = r0 < ROWS
    cmask = c0 < COLS
    full_mask = rmask[:, None] & cmask[None, :]
    off2d = r0[:, None] * COLS + c0[None, :]
    x = tl.load(x_ptr + off2d, mask=full_mask, other=0.0)
    xr = x.to(tl.float32)
    a = tl.acos(xr)
    triu = (c0[None, :] >= r0[:, None])
    y = tl.where(triu, a, 0.0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + off2d, y, mask=full_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape[-2], x.shape[-1]
        base = x.numel() // (rows * cols)
        rblk = min(32, triton.next_power_of_2(rows))
        cblk = min(64, triton.next_power_of_2(cols))
        grid = (base, triton.cdiv(rows, rblk), triton.cdiv(cols, cblk))
        _acos_triu_kernel[grid](x, out, rows, cols, BLOCK_ROWS=rblk, BLOCK_COLS=cblk)
        return out
