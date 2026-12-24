import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1, x2, out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    batch = tl.program_id(0)
    # x1: [batch, M, K], x2: [batch, K, N], out: [batch, M, N]
    x1_base = x1 + batch * M * K
    x2_base = x2 + batch * K * N
    out_base = out + batch * M * N

    # Load full matrices since they are small
    m_idx = tl.arange(0, M)
    k_idx = tl.arange(0, K)
    n_idx = tl.arange(0, N)

    a = tl.load(x1_base + m_idx[:, None] * K + k_idx[None, :])
    b = tl.load(x2_base + k_idx[:, None] * N + n_idx[None, :])

    result = tl.exp(a @ b)
    tl.store(out_base + m_idx[:, None] * N + n_idx[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x1.shape[0], x1.shape[1], x2.shape[2]), dtype=x1.dtype, device=x1.device)
        _bmm_exp_kernel[(x1.shape[0],)](x1, x2, out, M=x1.shape[1], N=x2.shape[2], K=x1.shape[2])
        return out
