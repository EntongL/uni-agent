import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_tanh_hardswish_linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                       M, N,
                                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    # Accumulator
    acc = tl.zeros((BM, BN), dtype=torch.float32)

    for k_start in range(0, N, BK):
        offs_k = k_start + tl.arange(0, BK)
        # Load x tile (BM, BK)
        x_tile = tl.load(x_ptr + offs_m[:, None] * N + offs_k[None, :])
        # Apply tanh
        x_tile = tl.math.tanh(x_tile)
        # Apply hardswish: x * relu6(x + 3) / 6
        x_tile = x_tile * tl.minimum(tl.maximum(x_tile + 3, 0), 6) / 6

        # Load W tile (BN, BK) - W is stored as (N, K)
        w_tile = tl.load(w_ptr + offs_n[:, None] * N + offs_k[None, :])

        acc += tl.dot(x_tile, tl.trans(w_tile))

    # Load bias
    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]

    # Store
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        M = x.shape[0]
        N = self.in_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 64
        BN = 64
        BK = 32

        grid = ((M // BM) * (N // BN),)
        fused_tanh_hardswish_linear_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N,
            BM=BM, BN=BN, BK=BK,
        )
        return out
