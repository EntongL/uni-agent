import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, N, dim, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one row of N columns along dim
    row = pid
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x = tl.where(mask, x, float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    denom = tl.sum(e, axis=0)
    y = e / denom
    # output shape: insert a new axis at `dim`
    # original shape (M, N) where N is along dim
    # after unsqueeze at dim: if dim==0 -> (1, M, N); if dim==1 -> (M, 1, N)
    if dim == 0:
        out_idx = row * N + offs
    else:
        out_idx = row * N + offs
    tl.store(Out + out_idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if self.dim == 0:
            M, N = x.shape
            out_shape = (1, M, N)
        else:
            M, N = x.shape
            out_shape = (M, 1, N)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        N = x.shape[-1]
        BLOCK_N = max(16, triton.next_power_of_2(N))
        grid = (x.shape[0],)
        _softmax_unsqueeze_kernel[grid](x, out, N, self.dim, BLOCK_N=BLOCK_N)
        return out
