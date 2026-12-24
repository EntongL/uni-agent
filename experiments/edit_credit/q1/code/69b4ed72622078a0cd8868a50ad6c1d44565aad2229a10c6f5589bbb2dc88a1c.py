import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _full_kernel(x_ptr, y_ptr, w_ptr, b_ptr, out_ptr,
                  M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr,
                  K_CONST: tl.constexpr, N_CONST: tl.constexpr):
    # x: (M, K), y: (K, K), w: (2N, K), b: (2N,), out: (M, N)
    # step1: t = x @ y  -> (M, K)
    # step2: z = t @ w.T + b  -> (M, 2N)
    # step3: out = z[:, :N] * sigmoid(z[:, N:])  -> (M, N)
    pid = tl.program_id(0)
    num_n_blocks = N_CONST // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BM
    n_start = pid_n * BN
    m_idx = m_start + tl.arange(0, BM)
    n_idx = n_start + tl.arange(0, BN)
    m_mask = m_idx < M

    # Step 1: compute t[m_idx, :] = x[m_idx, :] @ y  -> (BM, K_CONST)
    # t[m, k] = sum_j x[m, j] * y[j, k]
    # Load full x row: (BM, K_CONST)
    x_row = tl.load(x_ptr + m_idx[:, None] * K + tl.arange(0, K_CONST)[None, :],
                    mask=m_mask[:, None], other=0.0)
    # Load full y: (K_CONST, K_CONST)
    y_full = tl.load(y_ptr + tl.arange(0, K_CONST)[:, None] * K + tl.arange(0, K_CONST)[None, :])
    # t = x_row @ y_full  -> (BM, K_CONST)
    t_row = tl.dot(x_row, y_full)

    # Step 2: compute z for the needed columns
    # z[m, n] = sum_k t[m, k] * w[n, k] + b[n]
    # z[m, n+N] = sum_k t[m, k] * w[n+N, k] + b[n+N]
    w_a = tl.load(w_ptr + n_idx[:, None] * K + tl.arange(0, K_CONST)[None, :])
    w_b = tl.load(w_ptr + (n_idx + N_CONST)[:, None] * K + tl.arange(0, K_CONST)[None, :])
    b_a = tl.load(b_ptr + n_idx)
    b_b = tl.load(b_ptr + n_idx + N_CONST)

    z_a = tl.dot(t_row, tl.trans(w_a)) + b_a[None, :]
    z_b = tl.dot(t_row, tl.trans(w_b)) + b_b[None, :]

    # Step 3: GLU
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
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BM = 32
        BN = 32
        grid = ((M // BM) * (N // BN),)

        _full_kernel[grid](
            x, y, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BM=BM, BN=BN, K_CONST=K, N_CONST=N,
        )
        return out
