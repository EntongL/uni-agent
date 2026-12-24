import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_xor_kernel(X, XV, OUT,
                     B, C, H, W,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < B * C * H * W

    # x is contiguous (B, C, H, W); xv is (C, H, W) broadcast over B
    x = tl.load(X + offs, mask=mask)
    c = (offs // (H * W)) % C
    hw = offs % (H * W)
    xv = tl.load(XV + c * (H * W) + hw, mask=mask)

    # torch.sign -> {-1, 0, 1}
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))

    # value cast float -> int64 (matches torch .type(torch.int64))
    s_i = s.to(tl.int64)
    xv_i = xv.to(tl.int64)

    res = s_i ^ xv_i
    tl.store(OUT + offs, res, mask=mask)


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
        _sign_xor_kernel[grid](x, self.xor_value, out, B, C, H, W,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out
