import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_sigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # replicate torch.sign(x): -1 for x<0, 0 for x==0, 1 for x>0
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    y = tl.sigmoid(s)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)
        n_elements = x_flat.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sign_sigmoid_kernel[grid](x_flat, y_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
