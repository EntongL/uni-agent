import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear1_kernel(
    x_ptr, w1_ptr, b1_ptr, hidden_ptr,
    M,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # x: [M, K], w1: [N, K], b1: [N]
    # hidden = x @ w1.T + b1 -> [M, N]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_off = pid_m * BM + tl.arange(0, BM)
    n_off = pid_n * BN + tl.arange(0, BN)
    m_mask = m_off < M
    n_mask = n_off < N

    k_off = tl.arange(0, K)
    # x_tile: [BM, K]
    x_tile = tl.load(x_ptr + m_off[:, None] * K + k_off[None, :],
                     mask=m_mask[:, None], other=0.0)
    # w1_tile: [BN, K], need [K, BN] for dot product via sum
    w1_tile = tl.load(w1_ptr + n_off[:, None] * K + k_off[None, :],
                      mask=n_mask[:, None], other=0.0)
    # x_tile[:, :, None] is [BM, K, 1]
    # tl.trans(w1_tile)[None, :, :] is [1, K, BN]
    # product is [BM, K, BN], sum over axis=1 gives [BM, BN]
    acc = tl.sum(x_tile[:, :, None] * tl.trans(w1_tile)[None, :, :], axis=1)

    b1 = tl.load(b1_ptr + n_off, mask=n_mask, other=0.0)
    result = acc + b1[None, :]
    tl.store(hidden_ptr + m_off[:, None] * N + n_off[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _linear2_kernel(
    hidden_ptr, w2_ptr, b2_ptr, out_ptr,
    M, L,
    N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # hidden: [M, N], w2: [L, N], b2: [L]
    # out = hidden @ w2.T + b2 -> [M, L]
    pid_m = tl.program_id(0)
    pid_l = tl.program_id(1)

    m_off = pid_m * BM + tl.arange(0, BM)
    l_off = pid_l * BN + tl.arange(0, BN)
    m_mask = m_off < M
    l_mask = l_off < L

    n_off = tl.arange(0, N)
    # h_tile: [BM, N]
    h_tile = tl.load(hidden_ptr + m_off[:, None] * N + n_off[None, :],
                     mask=m_mask[:, None], other=0.0)
    # w2_tile: [BN, N], need [N, BN]
    w2_tile = tl.load(w2_ptr + l_off[:, None] * N + n_off[None, :],
                      mask=l_mask[:, None], other=0.0)
    # h_tile[:, :, None] is [BM, N, 1]
    # tl.trans(w2_tile)[None, :, :] is [1, N, BN]
    # product is [BM, N, BN], sum over axis=1 gives [BM, BN]
    acc = tl.sum(h_tile[:, :, None] * tl.trans(w2_tile)[None, :, :], axis=1)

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

    def forward(self, x):
        M, K = x.shape
        N = self.weight1.shape[0]
        L = self.weight2.shape[0]
        device = x.device

        hidden = torch.empty((M, N), device=device, dtype=torch.float32)
        out = torch.empty((M, L), device=device, dtype=torch.float32)

        BM1, BN1 = 64, 64
        grid1 = (M // BM1, N // BN1)
        _linear1_kernel[grid1](
            x, self.weight1, self.bias1, hidden,
            M,
            N=N, K=K,
            BM=BM1, BN=BN1,
        )

        BM2, BN2 = 64, 64
        grid2 = (M // BM2, L // BN2)
        _linear2_kernel[grid2](
            hidden, self.weight2, self.bias2, out,
            M, L,
            N=N,
            BM=BM2, BN=BN2,
        )
        return out
