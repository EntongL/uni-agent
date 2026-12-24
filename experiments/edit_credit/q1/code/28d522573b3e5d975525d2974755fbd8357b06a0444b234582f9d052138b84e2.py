import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_exp_kernel(X, W, OUT,
                      N, M,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N * M
    j = (offs % M).to(tl.int32)
    x = tl.load(X + offs, mask=mask)
    e = tl.exp(x)
    a = tl.load(W + j, mask=mask)
    out = tl.where(e >= 0.0, e, a * e)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        shape = x.shape
        ndim = x.dim()
        # PReLU weight: default 1.0, length = in_features (input.shape[1])
        W = torch.ones(shape[1], dtype=x.dtype, device=x.device)
        N = x.shape[0]
        M = shape[1]
        if ndim > 2:
            x2d = x.reshape(N, M)
        else:
            x2d = x
        out2d = torch.empty_like(x2d)
        total = N * M
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _prelu_exp_kernel[grid](x2d, W, out2d, N, M, BLOCK_SIZE=BLOCK_SIZE)
        if ndim > 2:
            return out2d.reshape(shape)
        return out2d
