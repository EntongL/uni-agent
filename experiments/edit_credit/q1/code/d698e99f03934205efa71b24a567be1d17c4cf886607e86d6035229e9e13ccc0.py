import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, N, dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x = tl.where(mask, x, float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    y = e / denom
    # output shape: dim=0 -> [1, N]; dim=1 -> [N, 1]
    if dim == 0:
        tl.store(Out + offs, y, mask=mask)
    else:
        tl.store(Out + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if self.dim == 0:
            out = torch.empty((1, x.shape[1]), device=x.device, dtype=x.dtype)
            grid = (x.shape[1],)
        else:
            out = torch.empty((x.shape[0], 1), device=x.device, dtype=x.dtype)
            grid = (x.shape[0],)
        N = x.shape[self.dim]
        _softmax_unsqueeze_kernel[grid](x, out, N, self.dim, BLOCK=N)
        return out
