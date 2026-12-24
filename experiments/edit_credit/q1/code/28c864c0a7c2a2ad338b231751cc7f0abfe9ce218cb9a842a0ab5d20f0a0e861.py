import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_pow_kernel(X, Y, exponent, NCOLS, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rmask = rm < NCOLS
    x = tl.load(X + rm[:, None] * NCOLS + rn[None, :], mask=rmask[:, None], other=0.0)
    e = tl.exp(x)
    e2 = e * e
    t = (e2 - 1.0) / (e2 + 1.0)
    t = t * t
    y = t * t
    tl.store(Y + rm[:, None] * NCOLS + rn[None, :], y, mask=rmask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.exponent = exponent
        self.linear = nn.Linear(in_features, out_features)
        self.tanh = nn.Tanh()

    def forward(self, x):
        lin = F.linear(x, self.linear.weight, self.linear.bias)
        t = F.tanh(lin)
        if self.exponent == 2:
            e2 = t * t
            out = torch.empty_like(e2)
            NCOLS = self.out_features
            BM = 64
            BN = 64
            grid = (triton.cdiv(e2.shape[0], BM), triton.cdiv(NCOLS, BN))
            _tanh_pow_kernel[grid](e2, out, self.exponent, NCOLS, BM=BM, BN=BN)
            return out
        return t ** self.exponent
