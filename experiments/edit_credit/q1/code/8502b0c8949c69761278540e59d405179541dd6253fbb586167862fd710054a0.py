import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_ge_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xf = x.to(tl.float32)
    # Match torch sigmoid numerics: use the stable form to avoid fp32 overflow,
    # then compute the same scalar op (1/(1+exp(-x))) and threshold at 0.5.
    xf_neg = -xf
    neg = tl.where(xf_neg > 0.0, xf_neg, -xf)
    e = tl.exp(-neg)
    sig = tl.where(xf_neg > 0.0, e, 1.0 / (1.0 + e))
    res = (sig >= 0.5).to(tl.int8)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty(N, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sigmoid_ge_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
