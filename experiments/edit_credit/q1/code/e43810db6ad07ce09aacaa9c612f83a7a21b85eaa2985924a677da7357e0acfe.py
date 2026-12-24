import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer1_kernel(
    x_ptr, w1_ptr, b1_ptr, hidden_ptr,
    M, N1, K1,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # hidden = x @ w1.T + b1
    # x: (M, K1), w1: (N1, K1), b1: (N1,), hidden: (M, N1)
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_idx = m_start + tl.arange(0, BM)
    n_idx = n_start + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K1, BK):
        k_idx = k + tl.arange(0, BK)
        x_block = tl.load(x_ptr + m_idx[:, None] * K1 + k_idx[None, :])
        w1_block = tl.load(w1_ptr + n_idx[:, None] * K1 + k_idx[None, :])
        # Manual dot product for full FP32 precision
        for ki in tl.static_range(BK):
            x_col = tl.load(x_ptr + m_idx * K1 + k + ki)
            w1_row = tl.load(w1_ptr + n_idx * K1 + k + ki)
            acc += x_col[:, None] * w1_row[None, :]

    b1_vals = tl.load(b1_ptr + n_idx)
    acc += b1_vals

    tl.store(hidden_ptr + m_idx[:, None] * N1 + n_idx[None, :], acc)


@triton.jit
def _layer2_kernel(
    hidden_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N2, N1,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # out = hidden @ w2.T + b2
    # hidden: (M, N1), w2: (N2, N1), b2: (N2,), out: (M, N2)
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_idx = m_start + tl.arange(0, BM)
    n_idx = n_start + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, N1, BK):
        for ki in tl.static_range(BK):
            h_col = tl.load(hidden_ptr + m_idx * N1 + k + ki)
            w2_row = tl.load(w2_ptr + n_idx * N1 + k + ki)
            acc += h_col[:, None] * w2_row[None, :]

    b2_vals = tl.load(b2_ptr + n_idx)
    acc += b2_vals

    tl.store(out_ptr + m_idx[:, None] * N2 + n_idx[None, :], acc)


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
        M = x.shape[0]
        N1 = self.hidden_features
        K1 = self.input_features
        N2 = self.output_features

        hidden = torch.empty((M, N1), device=x.device, dtype=torch.float32)
        out = torch.empty((M, N2), device=x.device, dtype=torch.float32)

        # Layer 1: hidden = x @ w1.T + b1
        BM1, BN1, BK1 = 64, 256, 8
        grid1 = (N1 // BN1, M // BM1)
        _layer1_kernel[grid1](
            x, self.weight1, self.bias1, hidden,
            M, N1, K1,
            BM=BM1, BN=BN1, BK=BK1,
        )

        # Layer 2: out = hidden @ w2.T + b2
        BM2, BN2, BK2 = 64, 512, 8
        grid2 = (N2 // BN2, M // BM2)
        _layer2_kernel[grid2](
            hidden, self.weight2, self.bias2, out,
            M, N2, N1,
            BM=BM2, BN=BN2, BK=BK2,
        )

        return out
