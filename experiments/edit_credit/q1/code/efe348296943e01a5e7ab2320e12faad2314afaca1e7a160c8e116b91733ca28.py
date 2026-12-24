import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(x_ptr, w_ptr, b_ptr, out_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    a_mask = rm < M
    a_ptrs = x_ptr + rm[:, None] * K + tl.arange(0, BK)[None, :]
    a = tl.load(a_ptrs, mask=a_mask[:, None], other=0.0)
    w_ptrs = w_ptr + rn[:, None] * K + tl.arange(0, BK)[None, :]
    w = tl.load(w_ptrs)
    acc = tl.dot(a, w.T)
    b = tl.load(b_ptr + rn)
    y = acc + b[None, :]
    silu = y * tl.sigmoid(y)
    out = tl.exp(silu) - 1
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], out, mask=a_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        M, K = x.shape
        N = self.linear.weight.shape[0]
        out = torch.empty_like(x)
        grid = ((M // 64) * (N // 64),)
        _silu_linear_expm1_kernel[grid](x, self.linear.weight, self.linear.bias, out, M, N, K, 64, 64, K)
        return out
