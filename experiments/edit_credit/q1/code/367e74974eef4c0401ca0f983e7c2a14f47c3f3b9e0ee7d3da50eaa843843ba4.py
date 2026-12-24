import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_lor_kernel(X, OUT, M, N, BR: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    ncb = N // BC
    pb = pid // ncb
    pc = pid - pb * ncb
    i0 = pb * BR
    j0 = pc * BC
    offs_i = i0 + tl.arange(0, BR)
    offs_j = j0 + tl.arange(0, BC)
    a = tl.load(X + offs_i[:, None] * N + offs_j[None, :])
    bt = tl.load(X + offs_j[None, :] * M + offs_i[:, None])
    r = (a > 0.0) | (bt > 0.0)
    tl.store(OUT + offs_i[:, None] * N + offs_j[None, :], r)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        BR = 32
        BC = 32
        nrb = M // BR
        ncb = N // BC
        grid = (nrb * ncb,)
        _relu_lor_kernel[grid](x, out, M, N, BR=BR, BC=BC)
        return out
