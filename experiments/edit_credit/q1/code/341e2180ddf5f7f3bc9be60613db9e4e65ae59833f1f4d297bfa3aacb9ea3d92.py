import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X, OUT, CD, C, D, K, BLOCK_C: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    cb = tl.program_id(1)
    db = tl.program_id(2)
    base = X + row * CD
    acc = tl.full((BLOCK_C, BLOCK_D), 1.0, dtype=tl.float32)
    for k in tl.static_range(K):
        offs_c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_d = db * BLOCK_D + tl.arange(0, BLOCK_D)
        ptrs = base + k * CD + offs_c[:, None] * D + offs_d[None, :]
        val = tl.load(ptrs)
        acc = acc * val
    offs_c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_d = db * BLOCK_D + tl.arange(0, BLOCK_D)
    oint = acc.to(tl.int64)
    tl.store(OUT + row * CD + offs_c[:, None] * D + offs_d[None, :], oint)


@triton.jit
def _fused_kernel(PI, OTHER, OUT, M, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M
    a = tl.load(PI + offs, mask=mask, other=0)
    b = tl.load(OTHER + offs, mask=mask, other=0).to(tl.int64)
    res = tl.bitwise_xor(a, b)
    tl.store(OUT + offs, res.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        B, C, D = x.shape
        CD = C * D
        BLOCK_C = 16
        BLOCK_D = 16
        K = CD // (BLOCK_C * BLOCK_D)
        num_cb = C // BLOCK_C
        num_db = D // BLOCK_D
        pi = torch.empty((B, C, D), device=x.device, dtype=torch.int64)
        _prod_kernel[(B, num_cb, num_db)](x, pi, CD, C, D, K,
                                          BLOCK_C=BLOCK_C, BLOCK_D=BLOCK_D)
        out = torch.empty((B, C, D), device=x.device, dtype=torch.float32)
        M = B * C * D
        BLOCK = 1024
        _fused_kernel[(triton.cdiv(M, BLOCK),)](pi, self.other, out, M, BLOCK=BLOCK)
        return out
