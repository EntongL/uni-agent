import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X, OUT, R, K, D0, D1,
                 BLOCK0: tl.constexpr, BLOCK1: tl.constexpr):
    r = tl.program_id(0)
    b0 = tl.program_id(1)
    b1 = tl.program_id(2)
    base = X + r * (K * D0 * D1)
    acc = tl.full((BLOCK0, BLOCK1), 1.0, dtype=tl.float32)
    for k in tl.static_range(K):
        offs0 = b0 * BLOCK0 + tl.arange(0, BLOCK0)
        offs1 = b1 * BLOCK1 + tl.arange(0, BLOCK1)
        ptrs = base + k * (D0 * D1) + offs0[:, None] * D1 + offs1[None, :]
        val = tl.load(ptrs)
        acc = acc * val
    offs0 = b0 * BLOCK0 + tl.arange(0, BLOCK0)
    offs1 = b1 * BLOCK1 + tl.arange(0, BLOCK1)
    oint = acc.to(tl.int64)
    tl.store(OUT + r * (D0 * D1) + offs0[:, None] * D1 + offs1[None, :], oint)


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
        R = x.shape[0]
        D0 = x.shape[-2]
        D1 = x.shape[-1]
        K = x.numel() // (R * D0 * D1)
        BLOCK0 = 16
        BLOCK1 = 16
        num_b0 = D0 // BLOCK0
        num_b1 = D1 // BLOCK1
        pi = torch.empty((R, D0, D1), device=x.device, dtype=torch.int64)
        _prod_kernel[(R, num_b0, num_b1)](x, pi, R, K, D0, D1,
                                          BLOCK0=BLOCK0, BLOCK1=BLOCK1)
        out = torch.empty((R, D0, D1), device=x.device, dtype=torch.float32)
        M = R * D0 * D1
        BLOCK = 1024
        _fused_kernel[(triton.cdiv(M, BLOCK),)](pi, self.other, out, M, BLOCK=BLOCK)
        return out
