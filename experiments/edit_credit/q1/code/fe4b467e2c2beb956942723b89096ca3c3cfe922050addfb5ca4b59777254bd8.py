import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_linear_kernel(X, W, B, Out, K, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)
    total_l = tl.zeros((BM, BN), dtype=X.dtype)
    total_r = tl.zeros((BM, BN), dtype=X.dtype)
    kidx = tl.arange(0, BN)
    for k in range(0, tl.cdiv(K, BN)):
        a = tl.load(X + rm[:, None] * K + (k * BN + kidx)[None, :], other=0)
        a = tl.sin(a)
        wl = tl.load(W + (k * BN + kidx)[:, None] * K + kidx[None, :])
        wr = tl.load(W + (k * BN + kidx)[:, None] * K + (K // 2 + kidx)[None, :])
        total_l += tl.dot(a, wl)
        total_r += tl.dot(a, wr)
    hl = total_l + tl.load(B + kidx)[None, :]
    hr = total_r + tl.load(B + K // 2 + kidx)[None, :]
    result = hl * tl.sigmoid(hr)
    tl.store(Out + rm[:, None] * (K // 2) + kidx[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        k = self.dense.in_features
        out = torch.empty(x.shape[0], k // 2, device=x.device, dtype=x.dtype)
        grid = (x.shape[0] // 64,)
        _glu_linear_kernel[grid](x, self.dense.weight, self.dense.bias, out, k, BM=64, BN=64)
        return out
