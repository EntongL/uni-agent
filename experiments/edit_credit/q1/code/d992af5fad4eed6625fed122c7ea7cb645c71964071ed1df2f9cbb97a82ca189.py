import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_glu_kernel(x_ptr, y_ptr, w_ptr, b_ptr, out_ptr,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    K_CONST: tl.constexpr):
    # x: (M, K)  y: (K, K)  w: (2N, K)  b: (2N,)  out: (M, N)
    # result = GLU( (x @ y) @ w.T + b )
    pid = tl.program_id(0)
    num_n_blocks = N // BN
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BM
    n_start = pid_n * BN
    m_idx = m_start + tl.arange(0, BM)
    m_mask = m_idx < M

    # Phase 1: compute t_row = x[m_idx, :] @ y  -> (BM, K_CONST)
    t_row = tl.zeros((BM, K_CONST), dtype=tl.float32)
    for j0 in range(0, K_CONST, BK):
        j_idx = j0 + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + m_idx[:, None] * K + j_idx[None, :],
                         mask=m_mask[:, None], other=0.0)
        y_tile = tl.load(y_ptr + j_idx[:, None] * K + tl.arange(0, K_CONST)[None, :],
                         other=0.0)
        t_row += tl.dot(x_tile, y_tile)

    # Phase 2: compute z = t_row @ w.T + b for the needed columns
    n_idx = n_start + tl.arange(0, BN)
    n_mask = n_idx < N

    w_a = tl.load(w_ptr + n_idx[:, None] * K + tl.arange(0, K_CONST)[None, :],
                  mask=n_mask[:, None], other=0.0)
    w_b = tl.load(w_ptr + (n_idx + N)[:, None] * K + tl.arange(0, K_CONST)[None, :],
                  mask=n_mask[:, None], other=0.0)

    b_a = tl.load(b_ptr + n_idx, mask=n_mask, other=0.0)
    b_b = tl.load(b_ptr + n_idx + N, mask=n_mask, other=0.0)

    z_a = tl.dot(t_row, tl.trans(w_a)) + b_a[None, :]
    z_b = tl.dot(t_row, tl.trans(w_b)) + b_b[None, :]

    out = z_a * tl.sigmoid(z_b)

    out_idx = m_idx[:, None] * N + n_idx[None, :]
    tl.store(out_ptr + out_idx, out, mask=m_mask[:, None] & n_mask[None, :])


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
        BK = 32
        grid = ((M // BM) * (N // BN),)

        _mm_glu_kernel[grid](
            x, y, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK, K_CONST=K,
        )
        return out
