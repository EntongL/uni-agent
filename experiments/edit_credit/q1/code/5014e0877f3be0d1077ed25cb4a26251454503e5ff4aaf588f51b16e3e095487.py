import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _step1_mm(x_ptr, y_ptr, t_ptr,
              M, K,
              BM: tl.constexpr, K_CONST: tl.constexpr):
    # t = x @ y, x: (M, K), y: (K, K), t: (M, K)
    pid = tl.program_id(0)
    m_start = pid * BM
    m_idx = m_start + tl.arange(0, BM)
    m_mask = m_idx < M
    k_idx = tl.arange(0, K_CONST)

    x_row = tl.load(x_ptr + m_idx[:, None] * K + k_idx[None, :],
                    mask=m_mask[:, None], other=0.0)
    y_full = tl.load(y_ptr + k_idx[:, None] * K + k_idx[None, :])
    t_row = tl.dot(x_row, y_full)
    tl.store(t_ptr + m_idx[:, None] * K + k_idx[None, :],
             t_row, mask=m_mask[:, None])


@triton.jit
def _step2_glu(t_ptr, w_ptr, b_ptr, out_ptr,
               M, N, K,
               BM: tl.constexpr, BN: tl.constexpr,
               K_CONST: tl.constexpr, N_CONST: tl.constexpr):
    # z = t @ w.T + b, out = z[:, :N] * sigmoid(z[:, N:])
    pid = tl.program_id(0)
    num_n_blocks = N_CONST // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BM
    n_start = pid_n * BN
    m_idx = m_start + tl.arange(0, BM)
    n_idx = n_start + tl.arange(0, BN)
    m_mask = m_idx < M
    k_idx = tl.arange(0, K_CONST)

    t_row = tl.load(t_ptr + m_idx[:, None] * K + k_idx[None, :],
                    mask=m_mask[:, None], other=0.0)
    w_a = tl.load(w_ptr + n_idx[:, None] * K + k_idx[None, :])
    w_b = tl.load(w_ptr + (n_idx + N_CONST)[:, None] * K + k_idx[None, :])
    b_a = tl.load(b_ptr + n_idx)
    b_b = tl.load(b_ptr + n_idx + N_CONST)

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
        grid1 = (M // BM1,)
        _step1_mm[grid1](x, y, t, M, K, BM=BM1, K_CONST=K)

        BM2 = 32
        BN2 = 32
        grid2 = ((M // BM2) * (N // BN2),)
        _step2_glu[grid2](t, self.linear.weight, self.linear.bias, out,
                          M, N, K, BM=BM2, BN=BN2, K_CONST=K, N_CONST=N)
        return out
