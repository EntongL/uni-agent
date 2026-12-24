import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_glu(x_ptr, y_ptr, w_ptr, b_ptr, out_ptr,
               M, K, N,
               BM: tl.constexpr, BN: tl.constexpr,
               K_CONST: tl.constexpr, N_CONST: tl.constexpr):
    # t = x @ y            (M, K)
    # z = t @ w.T + b      (M, 2N)
    # out = z[:, :N] * sigmoid(z[:, N:])   (M, N)
    pid = tl.program_id(0)
    m_start = pid * BM
    m_idx = m_start + tl.arange(0, BM)
    m_mask = m_idx < M
    k_idx = tl.arange(0, K_CONST)

    x_row = tl.load(x_ptr + m_idx[:, None] * K + k_idx[None, :],
                    mask=m_mask[:, None], other=0.0)
    y_full = tl.load(y_ptr + k_idx[:, None] * K + k_idx[None, :])
    t_row = tl.dot(x_row, y_full)  # (BM, K)

    num_n_blocks = N_CONST // BN
    for nb in range(0, num_n_blocks):
        n_idx = nb * BN + tl.arange(0, BN)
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
        self.linear = nn.Linear(input_size, hidden_size * 2)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        K = x.shape[1]
        N = self.linear.weight.shape[0] // 2
        device = x.device

        out = torch.empty((M, N), device=device, dtype=torch.float32)

        BM = 32
        BN = 32
        grid = (M // BM,)
        _fused_glu[grid](x, y, self.linear.weight, self.linear.bias, out,
                         M, K, N, BM=BM, BN=BN, K_CONST=K, N_CONST=N)
        return out
