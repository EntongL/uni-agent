import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1_ptr, x2_ptr, out_ptr,
                    M, N, K,
                    BK: tl.constexpr):
    b = tl.program_id(0)
    m = tl.program_id(1)
    n = tl.program_id(2)

    acc = tl.zeros((), dtype=x1_ptr.dtype.element_ty)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask = offs_k < K
        a = tl.load(x1_ptr + b * M * K + m * K + offs_k, mask=mask, other=0.0)
        c = tl.load(x2_ptr + b * K * N + offs_k * N + n, mask=mask, other=0.0)
        acc += tl.sum(a * c)

    res = tl.exp(acc)
    tl.store(out_ptr + b * M * N + m * N + n, res)


def _launch(x1, x2, out, batch_size, M, N, K):
    BK = 16
    grid = (batch_size, M, N)
    _bmm_exp_kernel[grid](x1, x2, out, M, N, K, BK=BK)
    return out


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        batch_size, M, K = x1.shape
        _, K2, N = x2.shape
        out = torch.empty((batch_size, M, N), dtype=x1.dtype, device=x1.device)
        _launch(x1, x2, out, batch_size, M, N, K)
        return out
