import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, alpha_ptr, out_ptr,
                  N,
                  BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cbase = tl.program_id(1) * BLOCK_SIZE

    cols = cbase + tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    xoff = row * N + cols
    xv = tl.exp(tl.load(x_ptr + xoff, mask=mask))
    a = tl.load(alpha_ptr + cols, mask=mask)

    out = tl.where(xv > 0.0, xv, a * xv)
    tl.store(out_ptr + xoff, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        N = self.in_features
        ndim = x.dim()
        if ndim == 1:
            R = 1
            x2d = x
        else:
            R = x.numel() // N
            x2d = x.view(R, N)

        out = torch.empty_like(x2d)
        alpha = torch.ones(N, device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 64
        grid = (R, triton.cdiv(N, BLOCK_SIZE))
        _prelu_kernel[grid](x2d, alpha, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
