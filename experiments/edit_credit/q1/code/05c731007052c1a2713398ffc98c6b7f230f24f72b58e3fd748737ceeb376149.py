import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1_ptr, x2_ptr, out_ptr,
                    M, N, K,
                    BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0)
    pm = tl.program_id(1)
    pn = tl.program_id(2)

    offs_m = pm * BM + tl.arange(0, BM)
    offs_n = pn * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=x1_ptr.dtype.element_ty)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a = tl.load(x1_ptr + b * M * K + offs_m[:, None] * K + offs_k[None, :])
        c = tl.load(x2_ptr + b * K * N + offs_k[:, None] * N + offs_n[None, :])
        acc += tl.dot(a, c)

    res = tl.exp(acc)
    tl.store(out_ptr + b * M * N + offs_m[:, None] * N + offs_n[None, :], res)


def _launch(x1, x2, out, batch_size, M, N, K):
    BM = 16
    BK = 16
    BN = 16
    grid = (batch_size, triton.cdiv(M, BM), triton.cdiv(N, BN))
    _bmm_exp_kernel[grid](x1, x2, out, M, N, K, BM=BM, BK=BK, BN=BN)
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
