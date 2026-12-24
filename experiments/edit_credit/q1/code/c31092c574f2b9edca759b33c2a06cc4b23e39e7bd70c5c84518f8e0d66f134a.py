import torch
import triton
import triton.language as tl


@triton.jit
def _relu_coord_kernel(X, Y, Out, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < H * W
    row = offs // W
    col = offs % W
    xv = tl.load(X + offs, mask=mask)
    yv = tl.load(Y + offs, mask=mask)
    out = tl.maximum(yv + col, 0.0)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(y)
        B, C, H, W = x.shape
        total = B * C * H * W
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _relu_coord_kernel[grid](x, y, out, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
