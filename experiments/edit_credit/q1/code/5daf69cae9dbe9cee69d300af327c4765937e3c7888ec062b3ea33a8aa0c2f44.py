import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M,
    BM: tl.constexpr, N1: tl.constexpr, K1: tl.constexpr, N2: tl.constexpr,
    BN2: tl.constexpr,
):
    # x: (M, K1), w1: (N1, K1), b1: (N1,)
    # w2: (N2, N1), b2: (N2,)
    # hidden = x @ w1.T + b1   -> (BM, N1)
    # out = hidden @ w2.T + b2 -> (BM, BN2) per program
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BM
    m_off = m_start + tl.arange(0, BM)
    m_mask = m_off < M

    # Load x block: (BM, K1)
    x = tl.load(x_ptr + m_off[:, None] * K1 + tl.arange(0, K1)[None, :],
                mask=m_mask[:, None], other=0.0)

    # hidden = x @ w1.T + b1
    # Load w1 as (K1, N1) by indexing w1_ptr + n*K1 + k  ->  w1[n, k]
    # We want w1_T[k, n] = w1[n, k], so load with k rows, n cols
    w1_T = tl.load(w1_ptr + tl.arange(0, K1)[:, None] + tl.arange(0, N1)[None, :] * K1)
    hidden = tl.dot(x, w1_T)
    b1 = tl.load(b1_ptr + tl.arange(0, N1))
    hidden = hidden + b1[None, :]

    # out tile = hidden @ w2_tile.T + b2_tile
    # w2 is (N2, N1), w2_T is (N1, N2): w2_T[k, n] = w2[n, k]
    n2_start = pid_n * BN2
    n2_off = n2_start + tl.arange(0, BN2)
    w2_T = tl.load(w2_ptr + tl.arange(0, N1)[:, None] + n2_off[None, :] * N1)
    out_tile = tl.dot(hidden, w2_T)
    b2_tile = tl.load(b2_ptr + n2_off)
    out_tile = out_tile + b2_tile[None, :]

    tl.store(out_ptr + m_off[:, None] * N2 + n2_off[None, :], out_tile,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K1 = x.shape[1]
        N1 = self.weight1.shape[0]
        N2 = self.weight2.shape[0]
        out = torch.empty((M, N2), device=x.device, dtype=torch.float32)

        BM = 32
        BN2 = 64
        grid = (M // BM, N2 // BN2)
        _fused_linear_kernel[grid](
            x, self.weight1, self.bias1, self.weight2, self.bias2, out,
            M,
            BM=BM, N1=N1, K1=K1, N2=N2, BN2=BN2,
        )
        return out
