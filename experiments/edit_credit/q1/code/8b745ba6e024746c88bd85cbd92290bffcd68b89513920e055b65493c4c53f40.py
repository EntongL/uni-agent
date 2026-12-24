import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear1_kernel(
    x_ptr, w1_ptr, b1_ptr, hidden_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # x: [M, K], w1: [N, K], b1: [N]
    # hidden = x @ w1.T + b1 -> [M, N]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_off = pid_m * BM + tl.arange(0, BM)
    n_off = pid_n * BN + tl.arange(0, BN)
    m_mask = m_off < M
    n_mask = n_off < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_off = k0 + tl.arange(0, BK)
        k_mask = k_off < K
        x_tile = tl.load(x_ptr + m_off[:, None] * K + k_off[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w1_tile = tl.load(w1_ptr + n_off[None, :] * K + k_off[:, None],
                          mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(x_tile, w1_tile)

    b1 = tl.load(b1_ptr + n_off, mask=n_mask, other=0.0)
    result = acc + b1[None, :]
    tl.store(hidden_ptr + m_off[:, None] * N + n_off[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _linear2_kernel(
    hidden_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N, L,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # hidden: [M, N], w2: [L, N], b2: [L]
    # out = hidden @ w2.T + b2 -> [M, L]
    pid_m = tl.program_id(0)
    pid_l = tl.program_id(1)

    m_off = pid_m * BM + tl.arange(0, BM)
    l_off = pid_l * BN + tl.arange(0, BN)
    m_mask = m_off < M
    l_mask = l_off < L

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for n0 in range(0, N, BK):
        n_off = n0 + tl.arange(0, BK)
        n_mask = n_off < N
        h_tile = tl.load(hidden_ptr + m_off[:, None] * N + n_off[None, :],
                         mask=m_mask[:, None] & n_mask[None, :], other=0.0)
        w2_tile = tl.load(w2_ptr + l_off[None, :] * N + n_off[:, None],
                          mask=l_mask[None, :] & n_mask[:, None], other=0.0)
        acc += tl.dot(h_tile, w2_tile)

    b2 = tl.load(b2_ptr + l_off, mask=l_mask, other=0.0)
    result = acc + b2[None, :]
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
        device = x.device

        hidden = torch.empty((M, N), device=device, dtype=torch.float32)
        out = torch.empty((M, L), device=device, dtype=torch.float32)

        BM1, BN1, BK1 = 64, 64, 32
        grid1 = (M // BM1, N // BN1)
        _linear1_kernel[grid1](
            x, self.weight1, self.bias1, hidden,
            M, N, K,
            BM=BM1, BN=BN1, BK=BK1,
        )

        BM2, BN2, BK2 = 64, 64, 32
        grid2 = (M // BM2, L // BN2)
        _linear2_kernel[grid2](
            hidden, self.weight2, self.bias2, out,
            M, N, L,
            BM=BM2, BN=BN2, BK=BK2,
        )
        return out
