import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(X, Out, N,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * N + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < N
    x = tl.load(X + offs, mask=mask, other=float('-inf'))
    x = x.to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    sm = tl.sum(e / s, axis=0)  # sum of softmax values along the axis
    mean = sm / N
    tl.store(Out + pid, mean)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        ndim = x.dim()
        if dim < 0:
            dim = ndim + dim
        # x shape: [..., N] with N = x.shape[dim]
        N = x.shape[dim]
        # move reduction dim to the end, collapse the rest
        base = x.reshape(-1, N)
        out = torch.empty(base.shape[0], device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_mean_kernel[(base.shape[0],)](base, out, N, BLOCK_SIZE=BLOCK_SIZE)
        # restore shape: drop the reduction dim
        shape = list(x.shape)
        shape.pop(dim)
        return out.reshape(shape)
