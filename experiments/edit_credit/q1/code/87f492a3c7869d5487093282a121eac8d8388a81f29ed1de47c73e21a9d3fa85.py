import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    X, OUT,
    L, M,
    S, P, D,
    K,
    KK: tl.constexpr,
    BM: tl.constexpr,
):
    # Each program owns one contiguous row slice of the (b,c) plane.
    # b and c are scalars (constant per program) -> coalesced contiguous gathers.
    b = tl.program_id(0) // 16
    c = tl.program_id(0) % 16
    x_base = X + (b * 16 + c) * L
    out_base = OUT + (b * 16 + c) * M

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    k = tl.arange(0, KK)
    k_mask = k < K

    # loop tiles with tl.num_programs(0)
    for m0 in tl.range(0, M, nprog * BM):
        m = m0 + pid * BM + tl.arange(0, BM)
        m_mask = m < M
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
        KK = triton.next_power_of_2(max(1, self.K))
        # fixed grid of 256 programs (B*C = 1024 rows -> 4 tiles of BM=64 each)
        NPROG = 256
        BM = 64
        grid = (NPROG,)
        _sqrt_maxpool1d_kernel[grid](
            x, out, L, M,
            S, P, self.D,
            self.K,
            KK=KK, BM=BM,
        )
        return out
