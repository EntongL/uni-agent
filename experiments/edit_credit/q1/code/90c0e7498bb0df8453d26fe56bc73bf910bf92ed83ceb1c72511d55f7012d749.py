import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(X, W, OUT, N,
                       NCHUNK: tl.constexpr,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xf = tl.load(X + offs, mask=mask).to(tl.float32)
    e2 = tl.exp(2.0 * xf)
    th = (e2 - 1.0) / (e2 + 1.0)
    w = tl.load(W + (offs % NCHUNK), mask=mask).to(tl.float32)
    res = tl.maximum(th, 0.0) + w * tl.minimum(th, 0.0)
    tl.store(OUT + offs, res.to(X.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        xc = x.contiguous()
        x3 = xc.view(-1)
        N = x3.numel()
        out = torch.empty_like(xc)
        oc = out.view(-1)
        w = self.prelu.weight.detach().contiguous().float()
        c = x.shape[1]
        HW = x.shape[2] * x.shape[3]
        NCHUNK = c * HW
        BLOCK_SIZE = 1024
        grid = ((N + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        if grid[0] > 65535:
            BLOCK_SIZE = triton.cdiv(N, 65535)
            grid = ((N + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _tanh_prelu_kernel[grid](x3, w, oc, N,
                                 NCHUNK=NCHUNK, BLOCK_SIZE=BLOCK_SIZE)
        return out
