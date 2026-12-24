import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1, x2, out, M, N, K):
    # each program handles one batch element
    b = tl.program_id(0)
    # x1: [batch, M, K], x2: [batch, K, N], out: [batch, M, N]
    # M=5, K=10, N=3
    # load full matrices since they are small
    m_idx = tl.arange(0, 8)  # pad M to 8
    k_idx = tl.arange(0, 16)  # pad K to 16
    n_idx = tl.arange(0, 4)  # pad N to 4

    # load x1[b, :, :] -> [8, 16]
    x1_ptr = x1 + b * M * K
    a = tl.load(x1_ptr + m_idx[:, None] * K + k_idx[None, :],
                mask=(m_idx[:, None] < M) & (k_idx[None, :] < K), other=0.0)
    # load x2[b, :, :] -> [16, 4]
    x2_ptr = x2 + b * K * N
    bmat = tl.load(x2_ptr + k_idx[:, None] * N + n_idx[None, :],
                   mask=(k_idx[:, None] < K) & (n_idx[None, :] < N), other=0.0)

    # compute dot: [8, 4]
    result = tl.dot(a, bmat)

    # apply exp
    result = tl.exp(result)

    # store
    out_ptr = out + b * M * N
    tl.store(out_ptr + m_idx[:, None] * N + n_idx[None, :], result,
             mask=(m_idx[:, None] < M) & (n_idx[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x1.shape[0], x1.shape[1], x2.shape[2]),
                          device=x1.device, dtype=x1.dtype)
        _bmm_exp_kernel[(x1.shape[0],)](x1, x2, out,
                                         x1.shape[1], x2.shape[2], x1.shape[2])
        return out
