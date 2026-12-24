import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, w_ptr, bias_ptr, out_ptr, M,
                BM: tl.constexpr, BN: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0)
    num_n = (N // 2) // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    half_n = N // 2
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    in_cols = tl.arange(0, N)

    x = tl.load(x_ptr + offs_m[:, None] * N + in_cols[None, :])
    x = tl.sin(x)

    w1 = tl.load(w_ptr + offs_n[:, None] * N + in_cols[None, :])
    w2 = tl.load(w_ptr + (half_n + offs_n)[:, None] * N + in_cols[None, :])

    y1 = tl.dot(x, tl.trans(w1)) + tl.load(bias_ptr + offs_n)[None, :]
    y2 = tl.dot(x, tl.trans(w2)) + tl.load(bias_ptr + half_n + offs_n)[None, :]

    out = y1 * tl.sigmoid(y2)
    tl.store(out_ptr + offs_m[:, None] * half_n + offs_n[None, :], out)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        M = x.shape[0]
        N = self.in_features
        out = torch.empty((M, N // 2), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 32
        grid = ((M // BM) * ((N // 2) // BN),)
        _glu_kernel[grid](
            x, self.dense.weight, self.dense.bias, out, M,
            BM=BM, BN=BN, N=N,
        )
        return out
