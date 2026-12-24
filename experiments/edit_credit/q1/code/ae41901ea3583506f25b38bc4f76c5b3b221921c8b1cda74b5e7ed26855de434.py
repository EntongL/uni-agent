import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, OUT,
                 B, C, H, W,
                 BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    total = B * C * H * W
    mask = offs < total

    x = tl.load(X + offs, mask=mask)

    # sign(x) as int64 via integer logic only
    pos = (x > 0).to(tl.int64)
    neg = (x < 0).to(tl.int64)
    s_i = pos - neg

    tl.store(OUT + offs, s_i, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, xor_value_shape):
        super().__init__()
        self.input_shape = input_shape
        self.xor_value = nn.Parameter(torch.randn(xor_value_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C, H, W), dtype=torch.int64, device=x.device)
        total = B * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _diag_kernel[grid](x, out, B, C, H, W,
                           BLOCK_SIZE=BLOCK_SIZE)
        return out
