import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_addcmul_kernel(x_ptr, bias_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # triu: zero out elements below the main diagonal.
    # x is (batch, height, width); diagonal is per (batch, row, col) with row==col.
    # Flatten index: idx = b*H*W + r*W + c. row = (idx // W) % H, col = idx % W.
    W = 5
    H = 5
    row = (offs // W) % H
    col = offs % W
    triu_mask = (row <= col) & mask
    x = tl.where(triu_mask, x, 0.0)
    bias = tl.load(bias_ptr + (offs % (H * W)), mask=mask, other=0.0)
    out = x + x * bias
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _triu_addcmul_kernel[grid](x, self.bias, out, N, BLOCK=BLOCK)
        return out
