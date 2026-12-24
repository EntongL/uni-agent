import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_addcmul_kernel(X, Y, Z, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    z = tl.load(Z + offs, mask=mask)
    # x = neg(x); x = addcmul(x, y, z)  =>  -x + y*z
    res = -x + y * z
    tl.store(Out + offs, res, mask=mask)


def _neg_addcmul_launch(x, y, z):
    out = torch.empty_like(x)
    total = x.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(total, BLOCK_SIZE),)
    _neg_addcmul_kernel[grid](x, y, z, out, total, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x, y, z):
        x = x.contiguous()
        y = y.contiguous()
        z = z.contiguous()
        return _neg_addcmul_launch(x, y, z)
