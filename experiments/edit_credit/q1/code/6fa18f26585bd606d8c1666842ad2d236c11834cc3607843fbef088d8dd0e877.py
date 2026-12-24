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

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_p = offs_p < P
    mask = mask_m[:, None, None] & mask_n[None, :, None] & mask_p[None, None, :]

    # destination indices
    dst_m = offs_m % M
    dst_n = offs_n % N
    dst_p = offs_p % P

    # source indices: src = dst - shift (mod dim)
    src_m = (dst_m - shift_b) % M
    src_n = (dst_n - shift_h) % N
    src_p = (dst_p - shift_w) % P

    x_ptrs = X + src_m[:, None, None] * sb + src_n[None, :, None] * sh + src_p[None, None, :] * sw
    y_ptrs = Y + dst_m[:, None, None] * sbm + dst_n[None, :, None] * shm + dst_p[None, None, :] * swm

    x = tl.load(x_ptrs, mask=mask)
    tl.store(y_ptrs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        y = torch.empty_like(x)
        if x.dim() == 3:
            M, N, P = x.shape
            sb, sh, sw = x.stride(0), x.stride(1), x.stride(2)
            shift_b = self.shift[0]
            shift_h = self.shift[1]
            shift_w = self.shift[2] if len(self.shift) > 2 else 0
            x2, y2 = x, y
        else:
            x2 = x.reshape(x.shape[0], x.shape[1], -1)
            y2 = y.reshape(y.shape[0], y.shape[1], -1)
            M, N, P = x2.shape
            sb, sh, sw = x2.stride(0), x2.stride(1), x2.stride(2)
            shift_b = self.shift[0]
            shift_h = self.shift[1]
            shift_w = 0

        BM, BN, BP = 8, 16, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), triton.cdiv(P, BP))
        _roll3d_kernel[grid](
            x2, y2, M, N, P,
            sb, sh, sw,
            y2.stride(0), y2.stride(1), y2.stride(2),
            shift_b, shift_h, shift_w,
            BM=BM, BN=BN, BP=BP,
        )
        return y
