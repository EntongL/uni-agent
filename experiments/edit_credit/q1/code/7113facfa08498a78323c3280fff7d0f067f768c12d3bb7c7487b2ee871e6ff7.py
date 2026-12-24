import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    a = tl.acos(x)
    row = offs // N
    col = offs - row * N
    y = tl.where(col >= row, a, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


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
