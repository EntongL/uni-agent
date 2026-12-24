import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_exp_kernel(X, W, OUT,
                      total, M,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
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
        M = shape[1]
        total = int(x.numel()) // M  # leading dim(s) * M, contiguous last dims
        W = torch.ones(M, dtype=x.dtype, device=x.device)
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _prelu_exp_kernel[grid](x, W, out, total, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
