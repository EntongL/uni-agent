import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N, K, L,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # x: [M, K]  w1: [N, K]  b1: [N]
    # w2: [L, N]  b2: [L]
    # hidden = x @ w1.T + b1   -> [M, N]
    # out    = hidden @ w2.T + b2 -> [M, L]
    pid_m = tl.program_id(0)
    pid_l = tl.program_id(1)

    m_off = pid_m * BM + tl.arange(0, BM)
    m_mask = m_off < M

    # Compute hidden = x @ w1.T for this m-tile, full N
    acc_hidden = tl.zeros((BM, N), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_off = k0 + tl.arange(0, BK)
        k_mask = k_off < K
        x_tile = tl.load(x_ptr + m_off[:, None] * K + k_off[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w1_tile = tl.load(w1_ptr + tl.arange(0, N)[None, :] * K + k_off[:, None],
                          mask=k_mask[:, None], other=0.0)
        acc_hidden += tl.dot(x_tile, w1_tile)

    b1 = tl.load(b1_ptr + tl.arange(0, N))
    hidden = acc_hidden + b1[None, :]

    # out = hidden @ w2.T + b2 for this l-tile
    # w2: [L, N], so w2[l, n] = w2_ptr + l * N + n
    l_off = pid_l * BM + tl.arange(0, BM)
    l_mask = l_off < L
    w2_tile = tl.load(w2_ptr + l_off[:, None] * N + tl.arange(0, N)[None, :],
                      mask=l_mask[:, None], other=0.0)
    acc_out = tl.dot(hidden, tl.trans(w2_tile))
    b2 = tl.load(b2_ptr + l_off, mask=l_mask, other=0.0)
    result = acc_out + b2[None, :]
    tl.store(out_ptr + m_off[:, None] * L + l_off[None, :], result,
             mask=m_mask[:, None] & l_mask[None, :])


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
        M, K = x.shape
        N = self.hidden_features
        L = self.output_features
        out = torch.empty((M, L), device=x.device, dtype=torch.float32)

        BM = 64
        BN = 64
        BK = 32
        grid = (M // BM, L // BM)
        _fused_linear_kernel[grid](
            x, self.weight1, self.bias1, self.weight2, self.bias2, out,
            M, N, K, L,
            BM=BM, BN=BN, BK=BK,
        )
        return out
