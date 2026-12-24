import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_hardshrink_gelu_kernel(x, w, b, out,
                                   M, N, K,
                                   lambda_hs,
                                   BLOCK_M, BLOCK_N, BLOCK_K):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    block_m = pid_m * BLOCK_M
    block_n = pid_n * BLOCK_N

    rm = block_m + tl.arange(0, BLOCK_M)
    rn = block_n + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x.dtype)
    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        x_ptrs = x + rm[:, None] * K + rk[None, :]
        w_ptrs = w + rn[None, :] * K + rk[:, None]  # w is (N, K), load W[n, k]
        x_tile = tl.load(x_ptrs)
        w_tile = tl.load(w_ptrs)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # add bias
    bias = tl.load(b + rn)
    acc += bias[None, :]

    # hardshrink
    hs = tl.where(tl.abs(acc) > lambda_hs, acc, 0)

    # GELU (exact tanh-free approx used by PyTorch default approx? No.)
    # nn.GELU() default approximates='none': 0.5*x*(1+erf(x/sqrt(2)))
    y = 0.5 * hs * (1 + tl.math.erf(hs / tl.sqrt(2)))

    out_ptrs = out + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, lambda_hardshrink):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.lambda_hardshrink = lambda_hardshrink

    def forward(self, x):
        M, K = x.shape
        N = self.linear.out_features
        w = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,)
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 32
        grid = (M // BLOCK_M, N // BLOCK_N)
        _linear_hardshrink_gelu_kernel[grid](x, w, b, out, M, N, K,
                                             self.lambda_hardshrink,
                                             BLOCK_M, BLOCK_N, BLOCK_K)
        return out
