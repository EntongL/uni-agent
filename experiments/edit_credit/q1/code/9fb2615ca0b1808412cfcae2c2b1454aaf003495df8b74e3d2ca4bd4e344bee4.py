import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_fwd(X, ALPHA, OUT,
                   N, in_features, rest,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + offs, mask=mask, other=0.0)
    e = tl.exp(x)

    # nn.PReLU(in_features) with in_features = shape[1]: channel dim is dim1.
    # flat index -> channel j = (offs // rest) % in_features, rest = prod(shape[2:]).
    j = (offs // rest) % in_features
    alpha = tl.load(ALPHA + j, mask=mask, other=0.0)

    # PReLU: out = max(e,0) + alpha * min(e,0)
    pos = tl.maximum(e, 0.0)
    neg = tl.minimum(e, 0.0)
    y = pos + alpha * neg
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.alpha = nn.Parameter(torch.empty(in_features).uniform_(0.0, 1.0))

    def forward(self, x):
        x = x.contiguous()
        in_features = self.in_features
        N = x.numel()
        rest = math.prod(x.shape[2:]) if x.dim() >= 2 else 1
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _exp_prelu_fwd[grid](x, self.alpha, out, N, in_features, rest,
                             BLOCK_SIZE=BLOCK_SIZE)
        return out
