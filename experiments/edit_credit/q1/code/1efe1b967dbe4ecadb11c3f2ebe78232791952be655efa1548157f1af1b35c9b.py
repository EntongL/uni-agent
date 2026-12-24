import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_ge_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sigmoid(x)
    ge = s >= 0.5
    tl.store(out_ptr + offs, ge, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        orig_shape = x.shape
        n = x.numel()
        x = x.reshape(-1)
        out = torch.empty_like(x, dtype=torch.bool)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _sigmoid_ge_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
