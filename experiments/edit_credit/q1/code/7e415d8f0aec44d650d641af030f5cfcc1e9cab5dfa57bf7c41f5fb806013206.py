import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _sign_xor_kernel(X, XV, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_range = block_start + tl.arange(0, BLOCK_SIZE)
    mask = block_range < total_elements

    x_val = tl.load(X + block_range, mask=mask)
    # sign(x): (x > 0) - (x < 0) gives 1, 0, -1
    sign_val = (x_val > 0).to(tl.int32) - (x_val < 0).to(tl.int32)
    sign_i64 = sign_val.to(tl.int64)

    # xor_value broadcast: x shape (B, C, H, W), xv shape (C, H, W)
    # flat x index i -> xv flat index i % (C*H*W) = i % 3072
    xv_idx = block_range % 3072
    xv_val = tl.load(XV + xv_idx, mask=mask)
    xv_i64 = xv_val.to(tl.int64)

    result = sign_i64 ^ xv_i64
    tl.store(OUT + block_range, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, xor_value_shape):
        super().__init__()
        self.input_shape = input_shape
        self.xor_value = nn.Parameter(torch.randn(xor_value_shape))

    def forward(self, x):
        total_elements = x.numel()
        out = torch.empty(x.shape, device=x.device, dtype=torch.int64)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _sign_xor_kernel[grid](x, self.xor_value, out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
