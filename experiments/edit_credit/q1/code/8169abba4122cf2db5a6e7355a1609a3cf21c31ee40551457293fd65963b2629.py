import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_linear_glu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # x is [M, K]; we compute neg(x) @ W^T where W is [N, K]
    # out = (neg(x) @ W^T + b) then GLU along dim=1 (N)
    # GLU: split N into two halves of N/2, out = first * sigmoid(second)
    # N = 2*K here (2*in_features)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_offs = k * BLOCK_K + offs_k
        k_mask = k_offs < K
        x_tile = tl.load(x_ptr + (offs_m[:, None] * K) + k_offs[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w_tile = tl.load(w_ptr + (offs_n[None, :] * K) + k_offs[:, None],
                         mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(tl.neg(x_tile), w_tile)

    # add bias
    b_tile = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += b_tile[None, :]

    # GLU: N = 2 * (N//2). First half is gate, second half is linear.
    # out[:, i] = acc[:, i] * sigmoid(acc[:, i + N//2])
    # We need to load the other half. Since N = 2*K and BLOCK_N tiles cover N,
    # the partner column for offs_n is offs_n + N//2 (if in first half) or offs_n - N//2 (if in second half).
    half_n = N // 2
    # Determine if this tile is in the first half
    # For simplicity, compute both halves: load the partner tile
    partner_n = tl.where(offs_n < half_n, offs_n + half_n, offs_n - half_n)
    partner_mask = partner_n < N
    # We need the partner's accumulated value. Recompute is wasteful; instead
    # we handle GLU by only computing first half tiles and storing result.
    # But grid covers all N. So: for first-half tiles, compute gate*sigmoid(linear).
    # For second-half tiles, store nothing (or same). Actually GLU output has size N//2.
    # So output is [M, N//2]. Only first-half tiles produce output.
    if pid_n * BLOCK_N < half_n:
        # This tile is in the first half (gate part)
        # Load the linear part (second half) values
        # We already have acc for this tile (gate). Need linear = acc for partner tile.
        # Recompute linear part for the partner columns
        acc_lin = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            k_offs = k * BLOCK_K + offs_k
            k_mask = k_offs < K
            x_tile = tl.load(x_ptr + (offs_m[:, None] * K) + k_offs[None, :],
                             mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            w_tile = tl.load(w_ptr + (partner_n[None, :] * K) + k_offs[:, None],
                             mask=partner_mask[None, :] & k_mask[:, None], other=0.0)
            acc_lin += tl.dot(tl.neg(x_tile), w_tile)
        b_lin = tl.load(b_ptr + partner_n, mask=partner_mask, other=0.0)
        acc_lin += b_lin[None, :]
        result = acc * tl.sigmoid(acc_lin)
        out_n = offs_n  # output column index (0..N//2-1)
        out_mask = m_mask[:, None] & (out_n < half_n)[None, :]
        tl.store(out_ptr + (offs_m[:, None] * half_n) + out_n[None, :],
                 result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = in_features  # GLU output size
        self.linear_layer = nn.Linear(in_features, 2 * in_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear_layer.weight  # [2*K, K]
        b = self.linear_layer.bias    # [2*K]
        M = x.shape[0]
        K = self.in_features
        N = 2 * K
        out = torch.empty((M, self.out_features), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N),)
        _neg_linear_glu_kernel[grid](
            x, w, b, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
