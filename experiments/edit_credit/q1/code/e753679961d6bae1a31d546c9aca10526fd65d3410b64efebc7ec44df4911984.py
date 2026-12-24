import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1, x2, out, M, N, K):
    # each program handles one batch element
    b = tl.program_id(0)
    # x1: [M, K], x2: [K, N] for this batch
    # compute full result since dimensions are small
    m = tl.arange(0, M)
    k = tl.arange(0, K)
    n = tl.arange(0, N)
    # load x1[b] : [M, K]
    a = tl.load(x1 + b * M * K + m[:, None] * K + k[None, :])
    # load x2[b] : [K, N]
    c = tl.load(x2 + b * K * N + k[:, None] * N + n[None, :])
    # matmul: [M, N]
    result = tl.dot(a, c)
    # exp
    result = tl.exp(result)
    # store
    tl.store(out + b * M * N + m[:, None] * N + n[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        batch, M, K = x1.shape
        _, K2, N = x2.shape
        out = torch.empty((batch, M, N), device=x1.device, dtype=x1.dtype)
        _bmm_exp_kernel[(batch,)](x1, x2, out, M, N, K)
        return out
