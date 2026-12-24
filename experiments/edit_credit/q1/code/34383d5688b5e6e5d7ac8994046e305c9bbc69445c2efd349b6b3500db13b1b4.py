import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(X, OUT, B, W, M, W2,
                      PL, PR, PV,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * M
    m = offs < total

    row = offs // M
    col = offs - row * M
    src = col - PL
    valid = (src >= 0) & (src < W)

    x = tl.load(X + row * W2 + src, mask=m & valid, other=PV)
    y = tl.cos(x)
    tl.store(OUT + offs, y, mask=m)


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

        BLOCK_SIZE = 128
        grid = (triton.cdiv(B * M, BLOCK_SIZE),)
        _pad1d_cos_kernel[grid](
            x, out, B, W, M, x.stride(1),
            self.pad_left, self.pad_right, self.padding_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
