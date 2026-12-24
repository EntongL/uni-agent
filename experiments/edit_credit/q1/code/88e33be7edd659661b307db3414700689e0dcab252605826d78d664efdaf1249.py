import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_glu_kernel(X, OUT,
                     M, H,  # rows, half-width (last_dim // 2)
                     BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < H
    mask2d = mask_m[:, None] & mask_n[None, :]

    # last dim size = 2*H. Left half cols [0, H), right half cols [H, 2H).
    # X row stride is 2*H.
    row_stride = 2 * H
    lptr = X + offs_m[:, None] * row_stride + offs_n[None, :]
    rptr = X + offs_m[:, None] * row_stride + (offs_n[None, :] + H)

    lx = tl.load(lptr, mask=mask2d, other=0.0)
    rx = tl.load(rptr, mask=mask2d, other=0.0)

    lx = tl.ceil(lx)
    rx = tl.ceil(rx)

    sig = tl.sigmoid(rx)
    out = lx * sig

    optr = OUT + offs_m[:, None] * H + offs_n[None, :]
    tl.store(optr, out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        H = K // 2
        out = torch.empty((M, H), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(H), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(H, BN))
        _ceil_glu_kernel[grid](x, out, M, H, BM=BM, BN=BN)
        return out
