import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_selu_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # softplus (default beta=1, threshold=20): x>20 -> x else log(1+exp(x))
    beta = 1.0
    threshold = 20.0
    xp = x * beta
    sp = tl.where(xp > threshold, xp, tl.log(1.0 + tl.exp(xp)))
    sp = sp / beta
    # SELU (alpha=1.0507009873554804934193349852946, scale=1.0507009873554804934193349852946)
    alpha = 1.0507009873554804934193349852946
    scale = 1.0507009873554804934193349852946
    selu = tl.where(sp > 0, scale * sp, scale * alpha * (tl.exp(sp) - 1.0))
    tl.store(Out + offs, selu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
