import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_exp_kernel(X, W, OUT, n, cf, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(X + offs, mask=mask)
    e = tl.exp(x)
    # PReLU channel is dim 1 (in_features); in C-contiguous layout it is offs % cf
    ch = offs % cf
    w = tl.load(W + ch, mask=mask)
    res = tl.where(e > 0, e, w * e)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        w = self.prelu.weight
        n = x.numel()
        cf = x.shape[1]
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _prelu_exp_kernel[grid](x, w, out, n, cf, BLOCK_SIZE=BLOCK_SIZE)
        return out
