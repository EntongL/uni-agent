import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_logor_trans_kernel(X, OUT, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    # out[i, j] = (x[i, j] > 0) | (x[j, i] > 0)   (relu(x) != 0  <=>  x > 0)
    # x[i, j] : row rm[a], col rn[b] -> offset rm[a]*N + rn[b]
    x_ij = tl.load(X + rm[:, None] * N + rn[None, :])
    # x[j, i] : row rn[b], col rm[a] -> offset rn[b]*N + rm[a]
    x_ji = tl.load(X + rn[None, :] * N + rm[:, None])
    a = x_ij > 0
    b = x_ji > 0
    res = a | b
    tl.store(OUT + rm[:, None] * N + rn[None, :], res)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)
        BM = 32
        BN = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _relu_logor_trans_kernel[grid](x, out, N, BM=BM, BN=BN)
        return out
