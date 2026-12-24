import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _copy_sqrt_kernel(
    x_ptr, s_ptr, N,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    inb = offs < N
    v = tl.load(x_ptr + offs, mask=inb, other=0.0)
    tl.store(s_ptr + offs, tl.sqrt(v), mask=inb)


@triton.jit
def _maxpool_kernel(
    s_ptr, out_ptr,
    B, C, L, Lout, KS, STR, PAD, DIL,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    n = B * C * Lout
    inb = offs < n

    l = offs % Lout
    bc = offs // Lout
    c = bc % C
    b = bc // C

    base = (STR * l) - PAD
    idx = (b * C + c) * L + base - 1
    m = inb & (idx >= 0) & (idx < L)
    x0 = tl.load(s_ptr + idx, mask=m, other=0.0)

    idx = (b * C + c) * L + base
    m = inb & (idx >= 0) & (idx < L)
    x1 = tl.load(s_ptr + idx, mask=m, other=float("-inf"))

    idx = (b * C + c) * L + base + 1
    m = inb & (idx >= 0) & (idx < L)
    x2 = tl.load(s_ptr + idx, mask=m, other=float("-inf"))

    pooled = tl.maximum(tl.maximum(x0, x1), x2)
    tl.store(out_ptr + offs, pooled, mask=inb)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        KS = self.kernel_size
        STR = self.stride
        PAD = self.padding
        DIL = self.dilation
        Lout = (L + 2 * PAD - DIL * (KS - 1) - 1) // STR + 1

        s = torch.empty_like(x)
        N = B * C * L
        BLK = 256
        _copy_sqrt_kernel[(triton.cdiv(N, BLK),)](x, s, N, BLK=BLK)

        out = torch.empty((B, C, Lout), dtype=x.dtype, device=x.device)
        BLK2 = 64
        n2 = B * C * Lout
        _maxpool_kernel[(triton.cdiv(n2, BLK2),)](
            s, out, B, C, L, Lout, KS, STR, PAD, DIL, BLK=BLK2,
        )
        return out
