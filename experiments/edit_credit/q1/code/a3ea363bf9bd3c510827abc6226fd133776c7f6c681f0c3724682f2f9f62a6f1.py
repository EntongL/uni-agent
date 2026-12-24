import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(X, OUT, W, M, W2, pad_left, pad_right,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    src = offs - pad_left
    in_bounds = (src >= 0) & (src < W)
    x = tl.load(X + row * W2 + src, mask=in_bounds & mask, other=0.0)
    y = tl.cos(x)
    tl.store(OUT + row * M + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.pad_left = int(padding_size[0])
        self.pad_right = int(padding_size[1])
        self.padding_value = padding_value

    def forward(self, x):
        B, W = x.shape
        x = x.contiguous()
        M = W + self.pad_left + self.pad_right
        out = torch.empty((B, M), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        grid = (B, triton.cdiv(M, BLOCK_SIZE))
        _pad1d_cos_kernel[grid](
            x, out, W, M, x.stride(1),
            self.pad_left, self.pad_right,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
