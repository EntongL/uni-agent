import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_row_sum_kernel(X, W, B, OUT,
                       N, eps,
                       BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X + row * N
    x = tl.load(base + offs, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    y = xc * rstd * w + b
    s = tl.sum(tl.where(mask, y, 0.0), axis=0)
    tl.store(OUT + row, s)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.num_features = num_features
        self.eps = 1e-5
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        Bsz, N = x.shape
        out = torch.empty((Bsz,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _ln_row_sum_kernel[(Bsz,)](x, self.weight, self.bias, out,
                                   N, self.eps,
                                   BLOCK_SIZE=BLOCK_SIZE)
        return out
