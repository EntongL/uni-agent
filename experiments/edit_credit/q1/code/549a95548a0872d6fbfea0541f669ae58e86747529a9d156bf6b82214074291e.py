import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_sub_kernel(X, Y, M, min_val, max_val, subtract_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    x = tl.load(X + offs, mask=mask)
    x = tl.maximum(tl.minimum(x, max_val), min_val)
    x = x - subtract_value
    tl.store(Y + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, min_val, max_val, subtract_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.subtract_value = subtract_value

    def forward(self, x):
        x = x.contiguous()
        M = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _clamp_sub_kernel[grid](x, y, M, self.min_val, self.max_val, self.subtract_value,
                                BLOCK_SIZE=BLOCK_SIZE)
        return y
