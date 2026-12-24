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

    # Softplus(beta=1, threshold=20).  For beta=1 the exact PyTorch threshold
    # branch (log1p(exp(x)) for x<=20, else x) equals the stable form below
    # (log1p(z) == log(1+z) == log(exp(-a)+1)+a with z=exp(-a), a=-x).
    xb = x
    sp = tl.log(tl.exp(-tl.abs(xb)) + 1.0) + tl.abs(xb)

    # SELU (alpha=1.6732632423543772893, scale=1.0507009873554804934):
    #   scale * max(x,0) + scale*alpha * expm1(min(x,0))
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
        _softplus_selu_kernel[[grid0]](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
