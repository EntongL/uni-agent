import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     M, K,
                     BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)

    x_base = x_ptr + offs_m[:, None] * (K * BLOCK_K) + offs_k[None, :]
    x0 = tl.load(x_base)
    x1 = tl.load(x_base + BLOCK_K)
    x2 = tl.load(x_base + 2 * BLOCK_K)

    prod = x0 * x1 * x2
    prod = prod.to(tl.int64)
    other = tl.load(other_ptr + offs_k).to(tl.int64)
    res = tl.bitwise_xor(prod, other[None, :]).to(tl.float32)

    out_base = out_ptr + offs_m[:, None] * BLOCK_K + offs_k[None, :]
    tl.store(out_base, res)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        M, K, C, D = x.shape
        out = torch.empty((M, 1, C, D), device=x.device, dtype=torch.float32)
        out2d = out.view(M, C * D)
        self_other = self.other.view(1, C * D)
        Keff = K * C * D
        BLOCK_K = C * D

        BLOCK_M = 16
        grid = (triton.cdiv(M, BLOCK_M),)
        _prod_xor_kernel[grid](x, self_other, out2d, M, Keff,
                               BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out
