import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (must be tl.constexpr to be accessible from @jit)
SCALE = tl.constexpr(1.0507009873554804934193349852946)
LAMBDA = tl.constexpr(1.0507009873554804934193349852946)


@triton.jit
def _selu_mean_kernel(X, W, B, OUT,
                      N, K, M,
                      BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_M: tl.constexpr):
    # One program handles a chunk of rows [start_n, start_n+BLOCK_N)
    start_n = tl.program_id(0) * BLOCK_N
    n_off = start_n + tl.arange(0, BLOCK_N)
    n_mask = n_off < N

    m_off = tl.arange(0, BLOCK_M)
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)
        x_ptrs = X + n_off[:, None] * K + k_off[None, :]
        x = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0)          # [BLOCK_N, BLOCK_K]
        # W is [M, K]; we need w_tile[k, m] = W[m, k]
        w_ptrs = W + m_off[None, :] * K + k_off[:, None]             # [BLOCK_K, BLOCK_M]
        w = tl.load(w_ptrs)
        acc += tl.dot(x, w)

    b_ptrs = B + m_off
    bias = tl.load(b_ptrs)
    acc += bias[None, :]

    # SELU elementwise: scale * (lambda*relu(x) + (1-lambda)*sinh(x))
    x = acc
    relu = tl.maximum(x, 0.0)
    # sinh(x) = (exp(x) - exp(-x)) / 2
    exp_pos = tl.exp(x)
    exp_neg = tl.exp(-x)
    sinh = (exp_pos - exp_neg) * 0.5
    selu = SCALE * (LAMBDA * relu + (1.0 - LAMBDA) * sinh)

    # mean over M (dim 1)
    out = tl.sum(selu, axis=1) / M  # [BLOCK_N]
    out_ptrs = OUT + n_off
    tl.store(out_ptrs, out, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()  # [M, K]
        b = self.linear.bias.contiguous()    # [M]
        N, K = x.shape
        M = w.shape[0]
        out = torch.empty((N,), dtype=x.dtype, device=x.device)

        BLOCK_N = 32
        BLOCK_K = 64
        BLOCK_M = 64
        grid = (triton.cdiv(N, BLOCK_N),)
        _selu_mean_kernel[grid](x, w, b, out, N, K, M,
                                BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_M=BLOCK_M)
        return out
