import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(X, Out, N_ROWS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N_ROWS
    x = tl.load(X + row * N_ROWS + cols, mask=mask)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    e = e / tl.sum(e, axis=0)
    out = tl.cos(e)
    tl.store(Out + row * N_ROWS + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        width = x.shape[-1]
        rows = x.numel() // width
        grid = (rows,)
        _softmax_cos_kernel[grid](x, out, width, BLOCK=triton.next_power_of_2(width))
        return out
