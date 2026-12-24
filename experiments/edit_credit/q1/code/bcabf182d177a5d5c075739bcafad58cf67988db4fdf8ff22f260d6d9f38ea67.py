import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_selu_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # Softplus default: beta=1, threshold=20
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    # SELU default: alpha=1.0507009873554805, scale=1.0507009873554805
    alpha = 1.0507009873554805
    scale = 1.0507009873554805
    res = tl.where(sp >= 0.0, scale * sp, scale * alpha * (tl.exp(sp) - 1.0))
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.view(-1, self.input_features)
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
