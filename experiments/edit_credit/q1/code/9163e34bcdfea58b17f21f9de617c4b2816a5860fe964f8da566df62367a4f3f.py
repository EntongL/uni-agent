import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_add_kernel(X, OUT, addition_value,
                     M, N,
                     BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x = tl.load(x_ptrs, mask=mask)
    x = x + addition_value

    # upper triangle: keep where col >= row
    triu_mask = offs_n[None, :] >= offs_m[:, None]
    res = tl.where(triu_mask, x, 0.0)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, addition_value):
        super().__init__()
        self.addition_value = addition_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _triu_add_kernel[grid](x, out, self.addition_value, M, N, BM=BM, BN=BN)
        return out
