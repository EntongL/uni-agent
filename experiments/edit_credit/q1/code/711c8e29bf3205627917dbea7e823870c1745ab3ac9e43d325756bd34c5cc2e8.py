import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1_ptr, x2_ptr, out_ptr,
                    M, N, K,
                    BLOCK_M: tl.constexpr,
                    BLOCK_N: tl.constexpr):
    b = tl.program_id(0)
    m = tl.program_id(1)
    n = tl.program_id(2)

    x1b = x1_ptr + b * (M * K)
    x2b = x2_ptr + b * (K * N)
    outb = out_ptr + b * (M * N)

    offs_m = m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K):
        a = tl.load(x1b + offs_m * K + k, mask=mask_m, other=0.0).to(tl.float32)
        c = tl.load(x2b + k * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc += a[:, None] * c[None, :]

    result = tl.exp(acc)
    optr = outb + offs_m[:, None] * N + offs_n[None, :]
    tl.store(optr, result.to(out_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


def _next_pow2(x):
    p = 1
    while p < x:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        B, M, K = x1.shape
        _, K2, N = x2.shape
        assert K == K2

        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        BLOCK_M = _next_pow2(M)
        BLOCK_N = _next_pow2(N)

        grid = (B, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _bmm_exp_kernel[grid](x1, x2, out, M, N, K,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
