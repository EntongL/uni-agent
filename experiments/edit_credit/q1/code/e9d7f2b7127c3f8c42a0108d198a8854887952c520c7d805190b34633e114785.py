import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    X, W, B, Y,
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # W is (N, K) with out = x @ W^T ; W[n, k]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    # promote to fp32 so the multiply-accumulate is done in fp32 (matches fp32 golden)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs).to(tl.float32)
        b = tl.load(w_ptrs).to(tl.float32)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n).to(tl.float32)
    acc += bias[None, :]

    # tanh then gelu epilogue
    tanh_val = tl.math.tanh(acc)
    gelu_val = 0.5 * tanh_val * (1.0 + tl.math.erf(tanh_val / 1.4142135623730951))

    out_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, gelu_val.to(Y.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = w.shape[0]
        x = x.contiguous()
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_gelu_kernel[grid](
            x, w, b, y, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return y
