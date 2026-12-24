import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(A, B, C, M, N, K):
    b = tl.program_id(0)
    m = tl.program_id(1)
    n = tl.program_id(2)
    base_a = A + b * M * K
    base_b = B + b * K * N
    base_c = C + b * M * N
    acc = tl.zeros((1, 1), dtype=A.dtype.element_ty)
    for k in tl.static_range(K):
        a = tl.load(base_a + m * K + k)
        bmat = tl.load(base_b + k * N + n)
        acc += a * bmat
    c = tl.exp(acc)
    tl.store(base_c + m * N + n, c)


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, K2, N = x2.shape
        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)
        _bmm_exp_kernel[(B, M, N)](x1, x2, out, M, N, K)
        return out
