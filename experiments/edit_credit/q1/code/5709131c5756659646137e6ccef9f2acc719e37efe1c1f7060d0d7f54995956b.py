import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1, x2, out, batch_size,
                     M: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0)
    # x1: [batch, M, K], x2: [batch, K, N], out: [batch, M, N]
    # Each program handles one batch element
    b = pid
    # Load x1 tile: [M, K]
    x1_ptr = x1 + b * M * K
    x2_ptr = x2 + b * K * N
    # x1 is [M, K], row-major
    m_idx = tl.arange(0, M)
    k_idx = tl.arange(0, K)
    n_idx = tl.arange(0, N)
    a = tl.load(x1_ptr + m_idx[:, None] * K + k_idx[None, :])  # [M, K]
    bmat = tl.load(x2_ptr + k_idx[:, None] * N + n_idx[None, :])  # [K, N]
    result = tl.dot(a, bmat)  # [M, N]
    result = tl.exp(result)
    out_ptr = out + b * M * N
    tl.store(out_ptr + m_idx[:, None] * N + n_idx[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x1.shape[0], x1.shape[1], x2.shape[2]),
                          device=x1.device, dtype=x1.dtype)
        _bmm_exp_kernel[(x1.shape[0],)](
            x1, x2, out, x1.shape[0],
            M=x1.shape[1], K=x1.shape[2], N=x2.shape[2],
        )
        return out
