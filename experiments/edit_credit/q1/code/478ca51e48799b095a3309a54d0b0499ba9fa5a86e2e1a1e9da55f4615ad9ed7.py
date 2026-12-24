import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, Wt, B, Out, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm = rm < M
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = tl.load(X + rm[:, None] * K + (k + tl.arange(0, BK))[None, :], mask=mm[:, None], other=0)
        w = tl.load(Wt + (k + tl.arange(0, BK))[:, None] * N + rn[None, :])
        acc += tl.dot(x.to(tl.float32), w.to(tl.float32))
    b = tl.load(B + rn)
    acc += b[None, :].to(tl.float32)
    t = tl.math.tanh(acc)
    inner = 0.7978845608028654 * (t + 0.044715 * t * t * t)
    gelu_val = t * 0.5 * (1.0 + tl.math.tanh(inner))
    out_ptr = Out + rm[:, None] * N + rn[None, :]
    tl.store(out_ptr, gelu_val.to(Out.dtype), mask=mm[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.empty_like(x)
        M, K = x.shape
        N = self.linear.weight.shape[0]
        Wt = self.linear.weight.t()
        BM, BN, BK = 64, 64, 32
        grid = ((M // BM) * (N // BN),)
        _fused_kernel[grid](x, Wt, self.linear.bias, out, M, N, K, BM, BN, BK)
        return out
