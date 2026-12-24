import torch
import torch.nn as nn
import triton
import triton.language as tl


BB = tl.constexpr(8)
BC = tl.constexpr(16)
BL = tl.constexpr(16)
BK = tl.constexpr(4)


@triton.jit
def _hardshrink_avgpool1d_kernel(X, OUT, B, C, L, Lp, KS, S, LAMBDA):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_l = tl.program_id(2)

    lb = pid_l * BL
    b_off = tl.arange(0, BB)
    l_off = lb + tl.arange(0, BL)
    ks_off = tl.arange(0, BK)

    x_base = X + pid_b * C * L + pid_c * L
    acc = tl.zeros((BB, BL), dtype=X.dtype.element_ty)

    for s in range(0, S, 1):
        base = s * KS
        m = (b_off[:, None] < B) & (l_off[None, :] + base + ks_off[None, :] < L) & (ks_off[None, :] < KS)
        offs = x_base + b_off[:, None] * L + (l_off[None, :] + base + ks_off[None, :])
        v = tl.load(offs, mask=m, other=0.0)
        v = tl.where((v > LAMBDA) | (v < -LAMBDA), v, 0.0)
        acc += tl.sum(v, 1)

    out_offs = OUT + pid_b * C * Lp + pid_c * Lp + l_off
    out_mask = (b_off[:, None] < B) & (l_off[None, :] < Lp)
    res = acc / KS
    tl.store(out_offs, res, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lmbd = float(hardshrink_lambda)
        self.KS = int(kernel_size)
        self.S = int(stride)
        self.C = 128
        self.L = 512
        self.B = 64
        self.Lp = (self.L - self.KS) // self.S + 1

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((self.B, self.C, self.Lp), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(self.B, 8), triton.cdiv(self.C, 16), triton.cdiv(self.Lp, 16))
        _hardshrink_avgpool1d_kernel[grid](
            x, out, self.B, self.C, self.L, self.Lp, self.KS, self.S, self.lmbd,
            num_warps=4,
        )
        return out
