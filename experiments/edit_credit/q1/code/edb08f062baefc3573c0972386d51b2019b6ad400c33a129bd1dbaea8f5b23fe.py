import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(X, W, OUT, N,
                       NCHUNK: tl.constexpr,
                       BLOCK_SIZE: tl.constexpr):
    # tanh in exact IEEE double precision: exp(2*x) is finite in fp64 for all
    # finite x, so tanh(x) = 1 - 2/(exp(2*x)+1) is mathematically exact here and
    # never overflows / never returns 0.  PReLU: out = relu(t) + w[c]*min(t,0).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask).to(tl.float64)
    x = tl.where(mask, x, 0.0)
    e = tl.exp(2.0 * x)
    t = 1.0 - (2.0 / (e + 1.0))
    w = tl.load(W + (offs % NCHUNK), mask=mask).to(tl.float64)
    res = tl.maximum(t, 0.0) + w * tl.minimum(t, 0.0)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        w = self.prelu.weight.detach().contiguous().float()
        c = x.shape[1]
        HW = x.shape[2] * x.shape[3]
        NCHUNK = c * HW
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = ((N + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        if grid[0] > 65535:
            BLOCK_SIZE = triton.cdiv(N, 65535)
            grid = ((N + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _tanh_prelu_kernel[grid](x, w, out, N, NCHUNK=NCHUNK, BLOCK_SIZE=BLOCK_SIZE)
        return out
