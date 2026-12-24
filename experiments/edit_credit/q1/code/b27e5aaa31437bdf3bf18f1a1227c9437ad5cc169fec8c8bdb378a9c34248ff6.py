import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, stride_row, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * stride_row
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    denom = tl.sum(e, axis=0)
    sm = e / denom
    tl.store(out_ptr + row * stride_row + offs, tl.cos(sm), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 3:
            b, h, w = x.shape
            row = h * w
            out = torch.empty_like(x)
            grid = (b, 1, 1)
            _softmax_cos_kernel[grid](x, out, row, row, BLOCK_SIZE=w)
        elif x.dim() == 2:
            m, n = x.shape
            out = torch.empty_like(x)
            grid = (m, 1, 1)
            _softmax_cos_kernel[grid](x, out, n, n, BLOCK_SIZE=n)
        else:
            out = torch.cos(torch.softmax(x, dim=self.dim))
        return out
