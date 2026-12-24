import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(X, W, B, OUT,
                             M, N, K,
                             HAS_BIAS: tl.constexpr,
                             BLOCK_M: tl.constexpr,
                             BLOCK_N: tl.constexpr,
                             BLOCK_K: tl.constexpr):
    # y = gelu(tanh(x @ W^T + b))
    # Linear implemented as an explicit per-output dot product with
    # tl.load / tl.trans / tl.sum (no tl.dot, which is unreliable on this NPU).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_row_ptrs = X + offs_m[:, None] * K + tl.arange(0, BLOCK_K)[None, :]
    w_row_ptrs = W + offs_n[:, None] * K + tl.arange(0, BLOCK_K)[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        xt = tl.load(x_row_ptrs).to(tl.float32)            # [M, K]
        wt = tl.load(w_row_ptrs).to(tl.float32)            # [N, K]
        wtT = tl.trans(wt)                                  # [K, N]
        acc += tl.sum(xt[:, :, None] * wtT[None, :, :], 1)  # [M, N]
        x_row_ptrs += BLOCK_K
        w_row_ptrs += BLOCK_K

    if HAS_BIAS:
        bias = tl.load(B + offs_n).to(tl.float32)
        acc = acc + bias[None, :]

    # y = gelu(tanh(linear))
    t = tl.math.tanh(acc)
    gelu = 0.5 * t * (1.0 + tl.math.erf(t * 0.7071067811865476))

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, gelu.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        has_bias = bias is not None
        if not has_bias:
            bias = torch.zeros((weight.shape[0],), device=x.device, dtype=x.dtype)

        M, K = x.shape
        N = weight.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_tanh_gelu_kernel[grid](x, weight, bias, out, M, N, K,
                                       has_bias,
                                       BLOCK_M, BLOCK_N, BLOCK_K)
        return out
