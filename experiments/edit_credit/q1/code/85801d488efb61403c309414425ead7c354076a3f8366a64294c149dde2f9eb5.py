import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W, B, Out, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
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
        # W is [N, K], we need W[rn, k] which is W + rn * K + k
        w = tl.load(W + rn[:, None] * K + (k + tl.arange(0, BK))[None, :])
        acc += tl.dot(x, tl.trans(w))
    b = tl.load(B + rn)
    acc += b[None, :]
    t = tl.math.tanh(acc)
    gelu_val = 0.5 * t * (1.0 + tl.math.erf(t * 0.7071067811865475244))
    out_ptr = Out + rm[:, None] * N + rn[None, :]
    tl.store(out_ptr, gelu_val, mask=mm[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.empty_like(x)
        M, K = x.shape
        N = self.linear.weight.shape[0]
        BM, BN, BK = 64, 64, 32
        grid = ((M // BM) * (N // BN),)
        _fused_kernel[grid](x, self.linear.weight, self.linear.bias, out, M, N, K, BM, BN, BK)
        return out
