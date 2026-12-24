import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mlp_layer_kernel(X, W, B, OUT, M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                      APPLY_RELU: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    x_ptrs = X + rm[:, None] * K + rk[None, :]
    w_ptrs = W + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK * N
    bias = tl.load(B + rn)
    acc = acc + bias[None, :]
    if APPLY_RELU:
        acc = tl.maximum(acc, 0.0)
    tl.store(OUT + rm[:, None] * N + rn[None, :], acc)


@triton.jit
def _cosine_kernel(Y1, Y2, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    y1 = tl.load(Y1 + rm[:, None] * N + rn[None, :])
    y2 = tl.load(Y2 + rm[:, None] * N + rn[None, :])
    dot = tl.sum(y1 * y2, axis=1)
    n1 = tl.sum(y1 * y1, axis=1)
    n2 = tl.sum(y2 * y2, axis=1)
    res = dot / tl.sqrt(n1 * n2)
    tl.store(OUT + rm, res)


def _linear_triton(x, w, b, relu):
    M, K = x.shape
    N = w.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BM = min(64, triton.next_power_of_2(M))
    BN = min(64, triton.next_power_of_2(N))
    BK = min(32, triton.next_power_of_2(K))
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _mlp_layer_kernel[grid](x, w, b, out, M, N, K, BM=BM, BN=BN, BK=BK, APPLY_RELU=relu)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(input_shape[1], 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, output_size),
        )

    def forward(self, x1, x2):
        L1, _a1, L2, _a2, L3 = self.sequential
        a1 = _linear_triton(x1, L1.weight, L1.bias, True)
        a2 = _linear_triton(a1, L2.weight, L2.bias, True)
        y1 = _linear_triton(a2, L3.weight, L3.bias, False)
        b1 = _linear_triton(x2, L1.weight, L1.bias, True)
        b2 = _linear_triton(b1, L2.weight, L2.bias, True)
        y2 = _linear_triton(b2, L3.weight, L3.bias, False)
        M = y1.shape[0]
        N = y1.shape[1]
        out = torch.empty((M,), device=y1.device, dtype=y1.dtype)
        BLOCK_N = min(64, triton.next_power_of_2(N))
        BLOCK_M = min(16, triton.next_power_of_2(M))
        _cosine_kernel[(triton.cdiv(M, BLOCK_M),)](y1, y2, out, M, N,
                                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
