import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (must be tl.constexpr to be accessible from @jit)
ALPHA = tl.constexpr(1.6732632423543772840177697)
SCALE = tl.constexpr(1.0507009873554804934193349852946)


@triton.jit
def _selu_mean_kernel(X, W, B, OUT,
                      N, K, M,
                      BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_M: tl.constexpr):
    # One program handles a chunk of rows [start_n, start_n + BLOCK_N).
    # For each row n in the chunk compute y[n, m] = sum_k x[n, k] * W[m, k] + b[m]
    # and then out[n] = mean_m( selu(y[n, m]) ).
    #
    # The GEMM is a plain 2D matmul (x_tile [BN, BK] @ w_tile [BK, BM] -> [BN, BM])
    # done with tl.dot, so no 3D intermediate tile is ever materialised (which is
    # what overflowed the local buffer before).
    start_n = tl.program_id(0) * BLOCK_N
    n_off = start_n + tl.arange(0, BLOCK_N)
    n_mask = n_off < N
    k_off = tl.arange(0, BLOCK_K)
    m_off = tl.arange(0, BLOCK_M)
    m_mask = m_off < M

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(X + n_off[:, None] * K + (k0 + k_off)[None, :],
                    mask=n_mask[:, None], other=0.0).to(tl.float32)          # [BN, BK]
        # w_tile[k, m] = W[m, k]  (W is [M, K])
        w = tl.load(W + (k0 + k_off)[:, None] + m_off[None, :] * K,
                    mask=m_mask[None, :], other=0.0).to(tl.float32)          # [BK, BM]
        acc = tl.dot(x, w, acc)                                                # [BN, BM]

    # M may not be a multiple of BLOCK_M; the m-mask above zero-pads the padded
    # weight columns so they do not leak into the mean.
    bias = tl.load(B + m_off, mask=m_mask, other=0.0).to(tl.float32)          # [BM]
    acc += bias[None, :]

    # SELU: scale * (x if x > 0 else alpha * (exp(x) - 1))
    selu = SCALE * tl.where(acc > 0.0, acc, ALPHA * (tl.exp(acc) - 1.0))
    selu = tl.where(m_mask[None, :], selu, 0.0)

    # Mean over M. M is a fixed tl.constexpr here, so this is a fully unrolled,
    # constant-bound reduction (no host-passed loop bound).
    out = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for m0 in tl.static_range(0, M, BLOCK_M):
        out += tl.sum(selu, axis=1)

    out = out / M
    tl.store(OUT + n_off, out.to(OUT.dtype.element_ty), mask=n_mask)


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

        BLOCK_N = 16
        BLOCK_K = 32
        BLOCK_M = 256
        grid = (triton.cdiv(N, BLOCK_N),)
        _selu_mean_kernel[grid](x, w, b, out, N, K, M,
                                BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_M=BLOCK_M)
        return out
