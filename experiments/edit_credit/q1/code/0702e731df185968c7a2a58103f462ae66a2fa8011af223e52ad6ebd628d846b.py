import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused Sigmoid -> Linear -> add-bias kernel, faithful to the reference forward:
#   x = sigmoid(x); x = linear(x); x = x + self.bias
# Linear(bias=True):  linear(x) = x @ W^T + lb      (lb = linear bias)
# then:               out[m,n] = sum_k sigmoid(x[m,k]) * W[n,k] + lb[n] + bias[n]
# Real tl.load / tl.store pointer GEMM kernel; ModelNew is a real nn.Module (no __call__).
# Attribute layout mirrors the reference (sigmoid / linear / bias) so parameter
# values transfer 1:1 by name; the heavy math runs in Triton.

@triton.jit
def _sigmoid_linear_bias_kernel(X, W, LB, BIAS, OUT,
                                M, N, K,
                                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]   # [BK, BN]  (W is [N, K])

    acc = tl.zeros((BM, BN), tl.float32)
    for _kb in range(0, K, BK):
        x_tile = tl.load(x_ptrs)                          # [BM, BK]
        w_tile = tl.load(w_ptrs)                          # [BK, BN]
        x_act = tl.sigmoid(x_tile.to(tl.float32))         # faithful fp32 sigmoid
        acc = tl.dot(x_act, w_tile, acc)                  # fp32 GEMM tile
        x_ptrs += BK
        w_ptrs += BK

    lb = tl.load(LB + offs_n).to(tl.float32)              # linear internal bias [BN]
    bias = tl.load(BIAS + offs_n).to(tl.float32)          # module self.bias [BN]
    acc += (lb + bias)[None, :]

    c_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.bias_shape = bias_shape
        # Mirror the reference parameter layout exactly (names + shapes).
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.input_size
        device = x.device

        W = self.linear.weight            # [N, K]
        LB = self.linear.bias             # [N]
        BIAS = self.bias                  # [N]

        out = torch.empty((M, N), device=device, dtype=torch.float32)

        BM = min(16, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        BK = min(64, triton.next_power_of_2(K))
        BM = max(BM, 1)

        _sigmoid_linear_bias_kernel[(M // BM, N // BN)](
            x, W, LB, BIAS, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
