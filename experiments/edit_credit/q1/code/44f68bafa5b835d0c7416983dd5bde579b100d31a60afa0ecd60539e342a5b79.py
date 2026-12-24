import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_ne_kernel(X, Out, ne_scalar, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    relu6 = tl.minimum(tl.maximum(x, 0.0), 6.0)
    ne = (relu6 != ne_scalar)
    tl.store(Out + block_offset, ne, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu6_ne_kernel[grid](x, out, float(self.in_features), n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
