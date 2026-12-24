import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_ne_kernel(X, Y, IN_FEATURES_FP, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    xr6 = tl.clamp(x, 0.0, 6.0)
    ne_mask = (xr6 != IN_FEATURES_FP)
    tl.store(Y + block_offset, ne_mask, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu6_ne_kernel[grid](x, y, float(self.in_features), n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
