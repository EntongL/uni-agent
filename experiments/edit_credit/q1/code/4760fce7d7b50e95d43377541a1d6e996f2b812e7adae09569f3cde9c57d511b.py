import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_fmod_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # tanh(x) = 2*sigmoid(2x) - 1  (sign-preserving, matches torch.tanh to ~1e-7)
    y = 2.0 * tl.sigmoid(2.0 * x) - 1.0
    # IEEE fmod(y, 1.0) for |y| < 1 is y (y >= 0) or y + 1 (y < 0).
    # Sign test done bit-wise on the IEEE-754 sign bit (robust, avoids tl.floor).
    neg = (y.to(tl.dtype.int32, bitcast=True) & 0x80000000) != 0
    y = tl.where(neg, y + 1.0, y)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.tanh = nn.Tanh()

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = x[0]
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_fmod_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
