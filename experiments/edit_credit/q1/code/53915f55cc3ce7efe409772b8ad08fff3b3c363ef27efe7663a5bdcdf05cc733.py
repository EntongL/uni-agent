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
    # Each program computes a BLOCK_M x BLOCK_N tile of the GLU output.
    # Output size is [M, K] (GLU halves the 2K linear output).
    # y = neg(x) @ W^T + b, shape [M, 2K]
    # GLU: out = y[:, :K] * sigmoid(y[:, K:])
    # For output column j (0..K-1), we need y[:, j] and y[:, j+K].

    pid = tl.program_id(0)
    num_n = tl.cdiv(K, BLOCK_N)  # output has K columns
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < K

    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_lin = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_offs = k * BLOCK_K + offs_k
        k_mask = k_offs < K
        x_tile = tl.load(x_ptr + (offs_m[:, None] * K) + k_offs[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w_gate = tl.load(w_ptr + (offs_n[None, :] * K) + k_offs[:, None],
                         mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        w_lin = tl.load(w_ptr + ((offs_n + K)[None, :] * K) + k_offs[:, None],
                        mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        neg_x = tl.neg(x_tile)
        acc_gate += tl.dot(neg_x, w_gate)
        acc_lin += tl.dot(neg_x, w_lin)

    b_gate = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    b_lin = tl.load(b_ptr + offs_n + K, mask=n_mask, other=0.0)
    acc_gate += b_gate[None, :]
    acc_lin += b_lin[None, :]

    result = acc_gate * tl.sigmoid(acc_lin)
    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptr + (offs_m[:, None] * K) + offs_n[None, :],
             result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = in_features
        self.linear_layer = nn.Linear(in_features, 2 * in_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear_layer.weight  # [2K, K]
        b = self.linear_layer.bias    # [2K]
        M = x.shape[0]
        K = self.in_features
        N = 2 * K
        out = torch.empty((M, self.out_features), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 32
        grid = ((M + BLOCK_M - 1) // BLOCK_M) * ((K + BLOCK_N - 1) // BLOCK_N)
        _neg_linear_glu_kernel[(grid,)](
            x, w, b, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
