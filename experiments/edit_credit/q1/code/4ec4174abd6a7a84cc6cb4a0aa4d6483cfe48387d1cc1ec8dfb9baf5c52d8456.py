import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_addcmul_kernel(X, Y, Z, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    xv = tl.load(X + offsets, mask=mask)
    yv = tl.load(Y + offsets, mask=mask)
    zv = tl.load(Z + offsets, mask=mask)
    # x = neg(x); x = addcmul(x, y, z) = x + y*z  =>  (-x) + y*z
    result = (-xv) + (yv * zv)
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x, y, z):
        x = x.contiguous()
        y = y.contiguous()
        z = z.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_addcmul_kernel[grid](x, y, z, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
