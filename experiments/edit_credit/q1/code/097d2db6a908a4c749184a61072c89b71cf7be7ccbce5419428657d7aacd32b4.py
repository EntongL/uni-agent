import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_glu_kernel(x_ptr, y_ptr, w_ptr, b_ptr, out_ptr,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # x: (M, K)  y: (K, K)  w: (2N, K)  b: (2N,)  out: (M, N)
    # result = GLU( (x @ y) @ w.T + b )
    pid = tl.program_id(0)
    num_n_blocks = N // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BM
    n_start = pid_n * BN

    # compute t = x @ y  for rows [m_start, m_start+BM), cols [n_start, n_start+BN)
    # t is (BM, BN)
    m_idx = m_start + tl.arange(0, BM)
    n_idx = n_start + tl.arange(0, BN)
    m_mask = m_idx < M

    # accumulate t = sum_k x[m, k] * y[k, n]
    t = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_idx = k0 + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + m_idx[:, None] * K + k_idx[None, :],
                         mask=m_mask[:, None], other=0.0)
        y_tile = tl.load(y_ptr + k_idx[:, None] * K + n_idx[None, :],
                         mask=(n_idx < N)[None, :], other=0.0)
        t += tl.dot(x_tile, y_tile)

    # now compute out = t @ w.T + b, then GLU
    # w is (2N, K), we need w[n, :] for n in [n_start, n_start+N) and [n_start+N, ...)
    # out[m, n] = t[m, n] * sigmoid(t[m, n+N]) * t[m, n+N]
    # Actually GLU: given z of shape (M, 2N), split into a=z[:, :N], b=z[:, N:]
    # out = a * sigmoid(b)
    # z = t @ w.T + b, where w is (2N, K), so z[m, j] = sum_k t[m,k] * w[j,k] + b[j]
    # We need z[m, n] and z[m, n+N] for n in [n_start, n_start+BN)
    # z[m, n] = sum_k t[m, k] * w[n, k] + b[n]
    # z[m, n+N] = sum_k t[m, k] * w[n+N, k] + b[n+N]

    # But t is (BM, BN) which is only a tile of the full (M, K) intermediate.
    # We need the full t row to compute z. Let me reconsider.
    # Actually t = x @ y is (M, K) where K = input_size = 256.
    # Then z = t @ w.T + b is (M, 2N).
    # So we need the full t row (BM, K) to compute z.

    # Let me restructure: compute full t row first, then z.
    # t_full[m, k] for k in [0, K)
    # This requires a different approach. Let me use a two-phase kernel.


@triton.jit
def _mm_glu_kernel_v2(x_ptr, y_ptr, w_ptr, b_ptr, out_ptr,
                       M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Phase 1: compute t = x @ y, shape (M, K)
    # Phase 2: compute z = t @ w.T + b, shape (M, 2N), then GLU -> (M, N)
    # We do both in one kernel by computing t for the needed rows, then z.
    pid = tl.program_id(0)
    num_n_blocks = N // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BM
    n_start = pid_n * BN
    m_idx = m_start + tl.arange(0, BM)
    m_mask = m_idx < M

    # Phase 1: compute t_row = x[m_idx, :] @ y  -> (BM, K)
    # t_row[m, k] = sum_j x[m, j] * y[j, k]
    t_row = tl.zeros((BM, K), dtype=tl.float32)
    for j0 in range(0, K, BK):
        j_idx = j0 + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + m_idx[:, None] * K + j_idx[None, :],
                         mask=m_mask[:, None], other=0.0)
        y_tile = tl.load(y_ptr + j_idx[:, None] * K + tl.arange(0, K)[None, :],
                         mask=tl.arange(0, K)[None, :] < K, other=0.0)
        t_row += tl.dot(x_tile, y_tile)

    # Phase 2: compute z = t_row @ w.T + b for the needed columns
    # z[m, n] = sum_k t_row[m, k] * w[n, k] + b[n]
    # z[m, n+N] = sum_k t_row[m, k] * w[n+N, k] + b[n+N]
    n_idx = n_start + tl.arange(0, BN)
    n_mask = n_idx < N

    # w_a = w[n_idx, :] shape (BN, K)
    # w_b = w[n_idx + N, :] shape (BN, K)
    w_a = tl.load(w_ptr + n_idx[:, None] * K + tl.arange(0, K)[None, :],
                  mask=n_mask[:, None], other=0.0)
    w_b = tl.load(w_ptr + (n_idx + N)[:, None] * K + tl.arange(0, K)[None, :],
                  mask=n_mask[:, None], other=0.0)

    b_a = tl.load(b_ptr + n_idx, mask=n_mask, other=0.0)
    b_b = tl.load(b_ptr + n_idx + N, mask=n_mask, other=0.0)

    # z_a = t_row @ w_a.T + b_a  -> (BM, BN)
    # z_b = t_row @ w_b.T + b_b  -> (BM, BN)
    z_a = tl.dot(t_row, tl.trans(w_a)) + b_a[None, :]
    z_b = tl.dot(t_row, tl.trans(w_b)) + b_b[None, :]

    # GLU: out = z_a * sigmoid(z_b)
    out = z_a * tl.sigmoid(z_b)

    out_idx = m_idx[:, None] * N + n_idx[None, :]
    tl.store(out_ptr + out_idx, out, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size, hidden_size * 2)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        K = self.input_size
        N = self.hidden_size
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BM = 32
        BN = 32
        BK = 32
        grid = ((M // BM) * (N // BN),)

        _mm_glu_kernel_v2[grid](
            x, y, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
