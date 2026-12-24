import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(X, ALPHA, OUT,
                      N, in_features, rest,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    e = tl.exp(x)
    # dim1 is the channel dim (size in_features); dims[2:] flattened size = rest
    j = (offs // rest) % in_features
    alpha = tl.load(ALPHA + j, mask=mask)
    pos = tl.maximum(e, 0.0)
    neg = tl.minimum(e, 0.0)
    out = pos + alpha * neg
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.alpha = nn.Parameter(torch.empty(in_features))
        nn.init.kaiming_uniform_(self.alpha, a=math.sqrt(5))

    def forward(self, x):
        x = x.contiguous()
        in_features = self.in_features
        N = x.numel()
        # rest = product of dims after the channel dim (dim1)
        rest = 1
        for d in x.shape[2:]:
            rest = rest * d
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _exp_prelu_kernel[grid](x, self.alpha, out, N, in_features, rest,
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
