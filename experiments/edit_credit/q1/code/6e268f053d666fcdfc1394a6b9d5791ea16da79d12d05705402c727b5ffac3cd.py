import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyelu_elu_kernel(
    X, Out,
    H, W,
    C, OH, OW,
    KH, KW,
    stride_h, stride_w,
    NEG_SLOPE, ALPHA, ONE,
    BM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_bc = tl.program_id(2)
    b = pid_bc // C
    c = pid_bc % C

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, OW)

    in_h = offs_m * stride_h
    in_w = offs_n * stride_w
    base = (b * C + c) * H * W

    mask_m = offs_m < OH
    mask_n = offs_n < OW
    mask2d = mask_m[:, None] & mask_n[None, :]

    neg_inf = float("-inf")
    mx = tl.full([BM, OW], neg_inf, dtype=X.dtype.element_ty)

    for i in range(KH):
        for j in range(KW):
            ih = in_h + i
            iw = in_w + j
            ptr = X + base + ih[:, None] * W + iw[None, :]
            valid = mask2d & (ih[:, None] < H) & (iw[None, :] < W)
            val = tl.load(ptr, mask=valid, other=neg_inf)
            mx = tl.maximum(mx, val)

    lr = tl.where(mx < 0, mx * NEG_SLOPE, mx)
    pos = lr > 0
    neg_part = ONE - tl.exp(-lr)
    lr2 = tl.where(pos, lr, ALPHA * neg_part)

    out_h = offs_m
    out_w = offs_n
    optr = Out + (b * C + c) * OH * OW + out_h[:, None] * OW + out_w[None, :]
    tl.store(optr, lr2, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        if isinstance(kernel_size, (tuple, list)):
            self.kh = int(kernel_size[0])
            self.kw = int(kernel_size[1])
        else:
            self.kh = int(kernel_size)
            self.kw = int(kernel_size)
        self.maxpool2d = nn.MaxPool2d(kernel_size)
        self.leakyrelu = nn.LeakyReLU()

    def forward(self, x):
        bsz, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        # MaxPool2d uses stride = kernel_size by default
        sh, sw = kh, kw
        OH = (H - kh) // sh + 1
        OW = (W - kw) // sw + 1

        out = torch.empty((bsz, C, OH, OW), device=x.device, dtype=x.dtype)

        BM = 16
        grid = (triton.cdiv(OH, BM), OW, bsz * C)
        _maxpool_leakyelu_elu_kernel[grid](
            x, out,
            H, W,
            C, OH, OW,
            kh, kw,
            sh, sw,
            0.01, 1.0, 1.0,
            BM=BM,
        )
        return out
