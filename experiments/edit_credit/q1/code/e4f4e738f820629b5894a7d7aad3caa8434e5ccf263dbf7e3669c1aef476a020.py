import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_kernel(x_ptr, y_ptr, t_ptr,
                M, K,
                BM: tl.constexpr, BK: tl.constexpr,
                K_CONST: tl.constexpr):
    # t = x @ y, x: (M, K), y: (K, K), t: (M, K)
    pid = tl.program_id(0)
    m_start = pid * BM
    m_idx = m_start + tl.arange(0, BM)
    m_mask = m_idx < M

    t_row = tl.zeros((BM, K_CONST), dtype=tl.float32)
    for j0 in range(0, K_CONST, BK):
        j_idx = j0 + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + m_idx[:, None] * K + j_idx[None, :],
                         mask=m_mask[:, None], other=0.0)
        y_tile = tl.load(y_ptr + j_idx[:, None] * K + tl.arange(0, K_CONST)[None, :])
        t_row += tl.dot(x_tile, y_tile)

    tl.store(t_ptr + m_idx[:, None] * K + tl.arange(0, K_CONST)[None, :],
             t_row, mask=m_mask[:, None])


@triton.jit
def _glu_linear_kernel(t_ptr, w_ptr, b_ptr, out_ptr,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr,
                        K_CONST: tl.constexpr):
    # z = t @ w.T + b, out = z[:, :N] * sigmoid(z[:, N:])
    # t: (M, K), w: (2N, K), b: (2N,), out: (M, N)
    pid = tl.program_id(0)
    num_n_blocks = N // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BM
    n_start = pid_n * BN
    m_idx = m_start + tl.arange(0, BM)
    m_mask = m_idx < M
    n_idx = n_start + tl.arange(0, BN)

    # Load t row: (BM, K_CONST)
    t_row = tl.load(t_ptr + m_idx[:, None] * K + tl.arange(0, K_CONST)[None, :],
                    mask=m_mask[:, None], other=0.0)

    # Load w tiles: (BN, K_CONST) each
    w_a = tl.load(w_ptr + n_idx[:, None] * K + tl.arange(0, K_CONST)[None, :])
    w_b = tl.load(w_ptr + (n_idx + N)[:, None] * K + tl.arange(0, K_CONST)[None, :])

    # Load biases
    b_a = tl.load(b_ptr + n_idx)
    b_b = tl.load(b_ptr + n_idx + N)

    # z_a = t_row @ w_a.T + b_a  -> (BM, BN)
    # z_b = t_row @ w_b.T + b_b  -> (BM, BN)
    z_a = tl.dot(t_row, tl.trans(w_a)) + b_a[None, :]
    z_b = tl.dot(t_row, tl.trans(w_b)) + b_b[None, :]

    out = z_a * tl.sigmoid(z_b)

    out_idx = m_idx[:, None] * N + n_idx[None, :]
    tl.store(out_ptr + out_idx, out, mask=m_mask[:, None])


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
        device = x.device

        t = torch.empty((M, K), device=device, dtype=torch.float32)
        out = torch.empty((M, N), device=device, dtype=torch.float32)

        BM1 = 32
        BK1 = 32
        grid1 = (M // BM1,)

        _mm_kernel[grid1](
            x, y, t,
            M, K,
            BM=BM1, BK=BK1, K_CONST=K,
        )

        BM2 = 32
        BN2 = 32
        grid2 = ((M // BM2) * (N // BN2),)

        _glu_linear_kernel[grid2](
            t, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BM=BM2, BN=BN2, K_CONST=K,
        )
        return out
