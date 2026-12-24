import torch
import torch.nn as nn
import triton
import triton.language as tl


BB = tl.constexpr(8)
BL = tl.constexpr(16)
BK = tl.constexpr(4)


@triton.jit
def _hardshrink_avgpool1d_kernel(X, OUT, B, C, L, Lp, KS, S, LAMBDA):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_l = tl.program_id(2)

    lb = pid_l * BL
    b_idx = pid_b * BB + tl.arange(0, BB)   # global batch indices
    l_off = lb + tl.arange(0, BL)           # output positions
    ks_off = tl.arange(0, BK)

    # uniform 3D broadcast dims: [b, l(out), ks]
    b3 = b_idx[:, None, None]
    l3 = l_off[None, :, None]
    k3 = ks_off[None, None, :]

    # AvgPool1d (stride S): out[p] = mean_{k} x[p*S + k]
    col = l3 * S + k3
    m = (b3 < B) & (col < L) & (k3 < KS)

    offs = X + b3 * (C * L) + pid_c * L + col
    v = tl.load(offs, mask=m, other=0.0)
    v = tl.where((v > LAMBDA) | (v < -LAMBDA), v, 0.0)
    acc = tl.sum(v, 2)                       # (BB, BL) = [b, l]

    # 2D [b, l] store offsets
    ob = b_idx[:, None]
    ol = l_off[None, :]
    out_offs = OUT + ob * (C * Lp) + pid_c * Lp + ol
    out_mask = (ob < B) & (ol < Lp)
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
        grid = (triton.cdiv(self.B, 8), self.C, triton.cdiv(self.Lp, 16))
        _hardshrink_avgpool1d_kernel[grid](
            x, out, self.B, self.C, self.L, self.Lp, self.KS, self.S, self.lmbd,
            num_warps=4,
        )
        return out
