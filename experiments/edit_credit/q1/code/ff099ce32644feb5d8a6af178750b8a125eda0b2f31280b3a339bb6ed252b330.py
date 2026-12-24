import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, NCOLS, DIM, BLOCK: tl.constexpr):
    # Each program handles one row of the input (NCOLS columns).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < NCOLS
    x = tl.load(X + row * NCOLS + offs, mask=mask, other=float('-inf'))
    x = tl.where(mask, x, float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    denom = tl.sum(e, axis=0)
    y = e / denom
    # unsqueeze along DIM:
    #   dim==0 -> out[1, row, col]
    #   dim==1 -> out[row, 1, col]
    if DIM == 0:
        tl.store(Out + (row * NCOLS + offs), y, mask=mask)
    else:
        tl.store(Out + (row * NCOLS + offs), y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out_shape = list(x.shape)
        out_shape.insert(self.dim, 1)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(N)
        _softmax_unsqueeze_kernel[(M,)](x, out, N, self.dim, BLOCK=BLOCK)
        return out
