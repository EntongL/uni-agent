import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_pad1d_cos_kernel(X, OUT, W, W2, M, PL, PV, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    base = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = base < M
    src = base - PL
    valid = (src >= 0) & (src < W)
    xv = tl.load(X + row * W2 + src, mask=mask & valid, other=PV)
    y = tl.cos(xv)
    tl.store(OUT + row * M + base, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.pad_left = int(padding_size[0])
        self.pad_right = int(padding_size[1])
        self.padding_value = float(padding_value)

    def forward(self, x):
        B, W = x.shape
        x = x.contiguous()
        M = W + self.pad_left + self.pad_right
        out = torch.empty((B, M), device=x.device, dtype=x.dtype)
        W2 = x.stride(1)
        BLOCK = 128
        grid = (B, triton.cdiv(M, BLOCK))
        _row_pad1d_cos_kernel[grid](
            x, out, W, W2, M,
            self.pad_left, self.padding_value,
            BLOCK_SIZE=BLOCK,
        )
        return out
