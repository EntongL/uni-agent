import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1, x2, out, M, N, K,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Each program handles one batch element's full output tile (M x N)
    batch = tl.program_id(0)
    # x1: [batch, M, K], x2: [batch, K, N], out: [batch, M, N]
    # Load full M x K and K x N since dimensions are small
    m_idx = tl.arange(0, BM)
    n_idx = tl.arange(0, BN)
    k_idx = tl.arange(0, BK)

    # x1 batch: [M, K]
    x1_ptr = x1 + batch * M * K
    a = tl.load(x1_ptr + m_idx[:, None] * K + k_idx[None, :])
    # x2 batch: [K, N]
    x2_ptr = x2 + batch * K * N
    b = tl.load(x2_ptr + k_idx[:, None] * N + n_idx[None, :])

    # matmul: [M, N]
    result = tl.dot(a, b)
    result = tl.exp(result)

    out_ptr = out + batch * M * N
    tl.store(out_ptr + m_idx[:, None] * N + n_idx[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        batch, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty((batch, M, N), device=x1.device, dtype=x1.dtype)
        _bmm_exp_kernel[(batch,)](x1, x2, out, M, N, K,
                                  BM=M, BN=N, BK=K)
        return out
