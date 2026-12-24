import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_sigmoid_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    y = tl.sigmoid(s)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 128
        grid = ((N + BLOCK - 1) // BLOCK,)
        _sign_sigmoid_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
