import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_selu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # Softplus: beta=1, threshold=20.
    # F.softplus(x, beta=1, threshold=20):
    #   result = where(x*beta > threshold, x, log(1+exp(x*beta))/beta)
    beta = 1.0
    threshold = 20.0
    expx = tl.exp(x * beta)
    logterm = tl.log(1.0 + expx) / beta
    sp = tl.where(x * beta > threshold, x, logterm)

    # SELU: alpha = scale = 1.0507009873554804934193349852946
    alpha = 1.0507009873554804934193349852946
    scale = 1.0507009873554804934193349852946
    pos = tl.maximum(sp, 0.0)
    neg = tl.minimum(sp, 0.0)
    selu = scale * (pos + (alpha * tl.exp(neg) - alpha))

    tl.store(Y + offs, selu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x2d = x.view(-1, self.input_features)
        out = torch.empty_like(x2d)
        N = x2d.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](x2d, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
