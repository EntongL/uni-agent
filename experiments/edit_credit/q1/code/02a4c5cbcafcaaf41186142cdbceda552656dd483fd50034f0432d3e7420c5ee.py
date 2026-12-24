import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(x_ptr, out_ptr,
                      M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0)
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    r = tl.sqrt(tl.maximum(1.0 - xc * xc, 0.0))
    s = tl.where(xc >= 0.0, 1.0, -1.0)
    a = tl.where(xc >= 0.0, 1.57079632679489661923 - tl.asin(r), tl.asin(r) + 1.57079632679489661923)
    triu_mask = (offs_m[:, None] <= offs_n[None, :]) & mask
    out = tl.where(triu_mask, a, 0.0)
    tl.store(ptrs, out, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        orig_shape = x.shape
        if x.dim() == 3 and x.shape[0] == 1:
            x2 = x.reshape(orig_shape[1], orig_shape[2])
            M, N = orig_shape[1], orig_shape[2]
        else:
            x2 = x
            M, N = x2.shape[0], x2.shape[1]

        x2 = x2.contiguous()
        out = torch.empty_like(x2)

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BM = min(BM, 64)
        BN = min(BN, 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _acos_triu_kernel[grid](x2, out, M, N, BLOCK_M=BM, BLOCK_N=BN)

        if len(orig_shape) == 3:
            return out.reshape(orig_shape)
        return out
