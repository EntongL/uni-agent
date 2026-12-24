import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_selu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    # Softplus(beta=1, threshold=20), mirroring nn.Softplus:
    #   out = x                       if x > 20
    #   out = log1p(exp(x))           otherwise
    # Use a numerically-stable log1p(exp(x)) = max(x,0) + log1p(exp(-|x|)).
    # log1p(exp(-|x|)) = log(exp(-|x|)+1); arg in [1,2] so log is well-conditioned.
    ax = tl.abs(x)
    stable = tl.maximum(x, 0.0) + tl.log(tl.exp(-ax) + 1.0)
    sp = tl.where(x > 20.0, x, stable)

    # SELU (alpha=1.6732632423543772893, scale=1.0507009873554804934):
    #   scale * max(y,0) + scale*alpha * expm1(min(y,0))
    # Softplus output is always >= 0, but compute the full SELU form to match.
    alpha = 1.6732632423543772893
    scale = 1.0507009873554804934
    pos = tl.maximum(sp, 0.0)
    neg = tl.minimum(sp, 0.0)
    selu = scale * pos + scale * alpha * (tl.exp(neg) - 1.0)

    tl.store(out_ptr + offs, selu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.view(-1, self.input_features)
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid0 = triton.cdiv(n_elements, BLOCK_SIZE)
        _softplus_selu_kernel[(grid0,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
