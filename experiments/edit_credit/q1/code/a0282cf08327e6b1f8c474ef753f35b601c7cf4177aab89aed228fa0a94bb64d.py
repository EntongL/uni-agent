import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_ge_half_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    s = tl.sigmoid(x)
    ge = (s >= 0.5)
    tl.store(out_ptr + offsets, ge, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_ge_half_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
