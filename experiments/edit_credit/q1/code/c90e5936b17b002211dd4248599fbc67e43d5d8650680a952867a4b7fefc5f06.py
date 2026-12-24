import torch
import torch.nn as nn
import triton
import triton.language as tl


def _pow2_ge(n):
    """smallest power of two >= n (no min/max builtin call)."""
    v = 1
    while v < n:
        v <<= 1
    return v


@triton.jit
def _sqrt_maxpool1d_kernel(
    X, OUT,
    C, L, M,
    S, P, D,
    K,
    KK: tl.constexpr,
    BM: tl.constexpr,
):
    # program id 0 = channel c, program id 1 = batch b
    c = tl.program_id(0)
    b = tl.program_id(1)
    x_base = X + (b * C + c) * L
    out_base = OUT + (b * C + c) * M

    k = tl.arange(0, KK)
    k_mask = k < K

    for m0 in tl.range(0, M, BM):
        m = m0 + tl.arange(0, BM)
        m_mask = m < M
        # gather window positions (BM, KK); scalar m-loop keeps the NPU tile small
        t = (S * m[:, None] - P + D * k[None, :]).to(tl.int64)
        valid = (t >= 0) & (t < L) & k_mask[None, :] & m_mask[:, None]
        xw = tl.load(x_base + t, mask=valid, other=float("-inf"))
        xm = tl.sqrt(tl.max(xw, axis=1))
        tl.store(out_base + m, xm, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.K = int(kernel_size)
        self.S = int(stride)
        self.P = int(padding)
        self.D = int(dilation)

    def forward(self, x):
        B, C, L = x.shape
        S = self.S
        P = self.P
        M = (L + 2 * P - self.D * (self.K - 1) - 1) // S + 1
        out = torch.empty((B, C, M), device=x.device, dtype=x.dtype)
        KK = _pow2_ge(self.K)
        BM = 64
        grid = (C, B)
        _sqrt_maxpool1d_kernel[grid](
            x, out, C, L, M,
            S, P, self.D,
            self.K,
            KK=KK, BM=BM,
        )
        return out
