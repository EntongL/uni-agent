import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_expm1_flat(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    r = tl.load(x_ptr + offs, mask=mask, other=0.0)
    r = tl.maximum(r, 0.0)
    y = tl.exp(r) - 1.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features=None):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        orig_shape = x.shape
        xf = x.contiguous().reshape(-1)
        N = xf.numel()
        out = torch.empty_like(xf)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _relu_expm1_flat[grid](xf, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
