import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1, x2, out):
    # x1: (batch, 5, 10), x2: (batch, 10, 3), out: (batch, 5, 3)
    batch = tl.program_id(0)

    # Load full x1[batch]: (5, 10) and x2[batch]: (10, 3)
    m_idx = tl.arange(0, 8)
    k_idx = tl.arange(0, 16)
    n_idx = tl.arange(0, 4)

    # x1[batch, m, k] - shape (8, 16) with masking
    x1_ptr = x1 + batch * 50
    a = tl.load(x1_ptr + m_idx[:, None] * 10 + k_idx[None, :],
                mask=(m_idx[:, None] < 5) & (k_idx[None, :] < 10), other=0.0)

    # x2[batch, k, n] - shape (16, 4) with masking
    x2_ptr = x2 + batch * 30
    b = tl.load(x2_ptr + k_idx[:, None] * 3 + n_idx[None, :],
                mask=(k_idx[:, None] < 10) & (n_idx[None, :] < 3), other=0.0)

    # Manual matmul: (8,16) x (16,4) -> (8,4)
    result = tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    # Apply exp
    result = tl.exp(result)

    # Store out[batch, m, n]
    out_ptr = out + batch * 15
    tl.store(out_ptr + m_idx[:, None] * 3 + n_idx[None, :], result,
             mask=(m_idx[:, None] < 5) & (n_idx[None, :] < 3))


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x1.shape[0], 5, 3), device=x1.device, dtype=x1.dtype)
        _bmm_exp_kernel[(x1.shape[0],)](x1, x2, out)
        return out
