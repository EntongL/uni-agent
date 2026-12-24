import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    X, OUT,
    S, OL,
    KS, STRIDE, PAD, DIL,
    BL: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    l = pid % OL
    t = pid // OL
    c = t % 16
    b = t // 16

    lo = l * STRIDE - PAD
    hi = lo + KS * DIL
    base = tl.minimum(lo, S - BL)
    offs = base + tl.arange(0, BL)
    k = tl.arange(0, BK)

    pos = offs[:, None] + (k[None, :] * DIL) + lo  # [BL, BK] in [lo, hi)
    msk = (pos >= lo) & (pos < hi) & (k[None, :] < KS)
    p = tl.where(msk, pos, 0)

    x = tl.sqrt(tl.load(X + (b * S + c) * S + p))
    x = tl.where(msk, x, 0.0)
    mx = tl.max(x, axis=0)  # [BK]

    kk = tl.arange(0, BK)
    out_idx = (lo + kk * DIL - (l * STRIDE)) // STRIDE
    msk2 = (kk < KS) & (out_idx >= 0) & (out_idx < OL)
    oi = tl.where(msk2, out_idx, 0)
    tl.store(OUT + b * (16 * OL) + c * OL + oi, mx, mask=msk2)


def _maxpool1d_out_size(L, kernel_size, stride, padding, dilation):
    # ceil mode = False
    effective = dilation * (kernel_size - 1) + 1
    return (L + 2 * padding - effective) // stride + 1


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        S = L
        OL = _maxpool1d_out_size(L, self.kernel_size, self.stride, self.padding, self.dilation)
        out = torch.empty((B, C, OL), dtype=x.dtype, device=x.device)
        KS = self.kernel_size
        DIL = self.dilation
        eff = DIL * (KS - 1) + 1
        BL = triton.next_power_of_2(eff)
        BK = triton.next_power_of_2(KS)
        grid = (B * C * OL,)
        _sqrt_maxpool1d_kernel[grid](
            x, out,
            S, OL,
            KS, self.stride, self.padding, DIL,
            BL=BL, BK=BK,
        )
        return out
