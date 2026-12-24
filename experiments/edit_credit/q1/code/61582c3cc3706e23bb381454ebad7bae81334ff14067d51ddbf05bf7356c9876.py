import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1, x2, out, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # x1: (batch, M, K), x2: (batch, K, N), out: (batch, M, N)
    # M=5, K=10, N=3
    batch = tl.program_id(0)
    # Load x1 tile: (BM, BK)
    m_idx = tl.arange(0, BM)
    k_idx = tl.arange(0, BK)
    n_idx = tl.arange(0, BN)

    # x1[batch, m, k]
    x1_ptr = x1 + batch * 5 * 10
    a = tl.load(x1_ptr + m_idx[:, None] * 10 + k_idx[None, :],
                mask=m_idx[:, None] < 5, other=0.0)
    # x2[batch, k, n]
    x2_ptr = x2 + batch * 10 * 3
    b = tl.load(x2_ptr + k_idx[:, None] * 3 + n_idx[None, :],
                mask=n_idx[None, :] < 3, other=0.0)

    # Matrix multiply: (BM, BK) x (BK, BN) -> (BM, BN)
    result = tl.dot(a, b)

    # Apply exp
    result = tl.exp(result)

    # Store
    out_ptr = out + batch * 5 * 3
    tl.store(out_ptr + m_idx[:, None] * 3 + n_idx[None, :], result,
             mask=(m_idx[:, None] < 5) & (n_idx[None, :] < 3))


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x1.shape[0], 5, 3), device=x1.device, dtype=x1.dtype)
        _bmm_exp_kernel[(x1.shape[0],)](x1, x2, out, BM=8, BN=4, BK=16)
        return out
