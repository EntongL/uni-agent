import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(X, W, B, Y,
                             M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Fused  Linear(x) -> tanh -> gelu  computed entirely in Triton.

    y = gelu( tanh( x @ W^T + b ) ), where W is the nn.Linear weight [N, K]
    (out_features x in_features) and B is the bias [N].

    One output tile (BM x BN) is produced per program.  The K reduction is
    accumulated with tl.dot, then the tanh and gelu nonlinearities are fused
    into the same kernel so the activation is written to a fresh buffer in one
    pass.  The weight tile is read directly as [BN, BK] (row = output channel,
    column = input feature), so tl.dot(a, b) yields [BM, BN] without a trans.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :])       # [BM, BK]
        b = tl.load(W + offs_n[:, None] * K + offs_k[None, :])       # [BN, BK]
        acc = tl.dot(a, b, acc)                                      # [BM, BN]

    bias = tl.load(B + offs_n)
    lin = acc + bias[None, :]

    # tanh(x) = 2 / (1 + exp(-2x)) - 1, via exp2 for speed.
    t = 2.0 / (1.0 + tl.exp2(-2.0 * (1.4426950408889634 * lin))) - 1.0

    # gelu(x) = 0.5 * x * (1 + tanh(x)).
    out = 0.5 * t * (1.0 + t)

    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], out)


class ModelNew(nn.Module):
    """Triton implementation of the reference operator:
        y = gelu( tanh( Linear(x) ) )

    The whole operator (matrix multiply + bias + tanh + gelu) is computed in a
    single fused Triton kernel.  The linear's weight/bias parameters are read
    directly as pointer arguments; no PyTorch GEMM or activation op is invoked.
    """

    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        x = x.contiguous()
        weight = self.linear.weight
        bias = self.linear.bias

        M, K = x.shape
        N = weight.shape[0]

        y = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_gelu_kernel[grid](x, weight, bias, y, M, N, K,
                                       BM=BM, BN=BN, BK=BK)
        return y
