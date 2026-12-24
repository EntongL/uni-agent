import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_xor_kernel(x_ptr, xv_ptr, out_ptr,
                     B, C, H, W,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * H * W
    mask = offs < total

    # x is (B, C, H, W); xor_value is (C, H, W) broadcast over B
    b = offs // (C * H * W)
    rem = offs % (C * H * W)
    c = rem // (H * W)
    hw = rem % (H * W)

    x = tl.load(x_ptr + offs, mask=mask)
    xv = tl.load(xv_ptr + c * (H * W) + hw, mask=mask)

    # torch.sign(x) -> {-1, 0, 1}
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))

    # cast to int64 (bit pattern) then bitwise xor
    si = s.to(tl.int64)
    xvi = xv.to(tl.int64)
    res = tl.bitwise_xor(si, xvi)

    tl.store(out_ptr + offs, res, mask=mask)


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
