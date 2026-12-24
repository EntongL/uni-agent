import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(X, Y,
                   M, N, P,
                   sb, sh, sw,
                   sbm, shm, swm,
                   shift_b, shift_h, shift_w,
                   BM: tl.constexpr, BN: tl.constexpr, BP: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_p = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_p = pid_p * BP + tl.arange(0, BP)

    # every index is wrapped modulo its dimension, so both source and
    # destination pointers stay in-bounds; the mask only trims real
    # destination elements so no OOB store ever occurs.
    dm = offs_m % M
    dn = offs_n % N
    dp = offs_p % P

    sm = (dm - shift_b) % M
    sn = (dn - shift_h) % N
    sp = (dp - shift_w) % P

    xp = X + sm[:, None, None] * sb + sn[None, :, None] * sh + sp[None, None, :] * sw
    yp = Y + dm[:, None, None] * sbm + dn[None, :, None] * shm + dp[None, None, :] * swm

    m3 = (offs_m < M)[:, None, None] & (offs_n < N)[None, :, None] & (offs_p < P)[None, None, :]
    val = tl.load(xp)
    tl.store(yp, val, mask=m3)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        y = torch.empty_like(x)
        if x.dim() == 3:
            M, N, P = x.shape
            x2, y2 = x, y
            shift_b = self.shift[0]
            shift_h = self.shift[1]
            shift_w = self.shift[2] if len(self.shift) > 2 else 0
        else:
            x2 = x.reshape(x.shape[0], x.shape[1], -1)
            y2 = y.reshape(y.shape[0], y.shape[1], -1)
            M, N, P = x2.shape
            shift_b = self.shift[0]
            shift_h = self.shift[1]
            shift_w = 0

        BM, BN, BP = 8, 16, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), triton.cdiv(P, BP))
        _roll3d_kernel[grid](
            x2, y2, M, N, P,
            x2.stride(0), x2.stride(1), x2.stride(2),
            y2.stride(0), y2.stride(1), y2.stride(2),
            shift_b, shift_h, shift_w,
            BM=BM, BN=BN, BP=BP,
        )
        return y
