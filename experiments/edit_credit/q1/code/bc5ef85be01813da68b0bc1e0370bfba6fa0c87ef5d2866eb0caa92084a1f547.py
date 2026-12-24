import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_bias_kernel(
    a_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # out = a @ W^T + b
    # a: (M, K), W: (N, K), b: (N,), out: (M, N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    m_rows = m_start + tl.arange(0, BLOCK_M)
    n_cols = n_start + tl.arange(0, BLOCK_N)
    m_mask = m_rows < M
    n_mask = n_cols < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=a_ptr.dtype.element_ty)
    for k_start in range(0, K, BLOCK_K):
        k_cols = k_start + tl.arange(0, BLOCK_K)
        a_tile = tl.load(a_ptr + m_rows[:, None] * K + k_cols[None, :],
                         mask=m_mask[:, None], other=0.0)
        # W is (N, K), we need W[n_cols, k_cols]
        w_tile = tl.load(w_ptr + n_cols[:, None] * K + k_cols[None, :],
                         mask=n_mask[:, None], other=0.0)
        acc += tl.dot(a_tile, tl.trans(w_tile))

    # Add bias
    bias = tl.load(b_ptr + n_cols, mask=n_mask, other=0.0)
    acc += bias[None, :]

    tl.store(out_ptr + m_rows[:, None] * N + n_cols[None, :],
             acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))
        self.input_features = input_features
        self.hidden_features = hidden_features
        self.output_features = output_features

    def forward(self, x):
        batch = x.shape[0]
        hidden = self.hidden_features
        out_feat = self.output_features

        # Temp buffer for intermediate
        h = torch.empty(batch, hidden, device=x.device, dtype=x.dtype)
        out = torch.empty(batch, out_feat, device=x.device, dtype=x.dtype)

        # Step 1: h = x @ W1^T + b1
        # x: (batch, input_features), W1: (hidden, input_features), h: (batch, hidden)
        BM1, BN1, BK1 = 64, 64, 32
        grid1 = (triton.cdiv(batch, BM1), triton.cdiv(hidden, BN1))
        _matmul_bias_kernel[grid1](
            x, self.weight1, self.bias1, h,
            batch, hidden, self.input_features,
            BLOCK_M=BM1, BLOCK_N=BN1, BLOCK_K=BK1,
        )

        # Step 2: out = h @ W2^T + b2
        # h: (batch, hidden), W2: (out_feat, hidden), out: (batch, out_feat)
        BM2, BN2, BK2 = 64, 64, 32
        grid2 = (triton.cdiv(batch, BM2), triton.cdiv(out_feat, BN2))
        _matmul_bias_kernel[grid2](
            h, self.weight2, self.bias2, out,
            batch, out_feat, hidden,
            BLOCK_M=BM2, BLOCK_N=BN2, BLOCK_K=BK2,
        )

        return out
