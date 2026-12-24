import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(X, D, OUT, N, C, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    c = (offs // (H * W)) % C
    d = tl.load(D + c, mask=mask)
    sig = tl.sigmoid(x)
    y = sig / d
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        self.divisor = nn.Parameter(torch.randn(divisor_shape))

    def forward(self, x):
        x = x.contiguous()
        d = self.divisor.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        shape = x.shape
        C = shape[1]
        H = shape[2]
        W = shape[3]
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sigmoid_div_kernel[grid](x, d, out, N, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
