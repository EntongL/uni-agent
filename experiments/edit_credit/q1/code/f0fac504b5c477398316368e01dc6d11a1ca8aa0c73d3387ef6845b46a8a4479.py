import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardshrink_avgpool1d_kernel(X, OUT,
                                 C, L, Lp,
                                 KS, S,
                                 LAMBDA,
                                 BLOCK_B, BLOCK_C, BLOCK_L, BLOCK_KS):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_l = tl.program_id(2)

    lb = pid_l * BLOCK_L
    b_off = tl.arange(0, BLOCK_B)
    c_off = tl.arange(0, BLOCK_C)
    l_off = lb + tl.arange(0, BLOCK_L)
    ks_off = tl.arange(0, BLOCK_KS)

    x_base = X + pid_b * C * L + pid_c * L
    acc = tl.zeros((BLOCK_B, BLOCK_L), dtype=X.dtype.element_ty)

    for s in range(0, S, 1):
        base = s * KS
        kmask = (ks_off < KS) & (l_off + base + ks_off < L)
        m = (b_off[:, None] < B) & (l_off[None, :] + base + ks_off[None, :] < L) & (ks_off[None, :] < KS)
        offs = x_base + b_off[:, None] * L + (l_off[None, :] + base + ks_off[None, :])
        v = tl.load(offs, mask=m, other=0.0)
        v = tl.where((v > LAMBDA) | (v < -LAMBDA), v, 0.0)
        acc += tl.sum(v, 1)

    out_offs = OUT + pid_b * C * Lp + pid_c * Lp + l_off
    out_mask = (b_off[:, None] < B) & (l_off[None, :] < Lp)
    res = acc / KS
    tl.store(out_offs, res, mask=out_mask)


B = 64
IC = 128
L = 512
KS = 3
ST = 1
LP = (L - KS) // ST + 1


def _launch(X, OUT, C, L, Lp, KS, S, LAMBDA, dev):
    BLOCK_B = 8
    BLOCK_C = 16
    BLOCK_L = 16
    BLOCK_KS = 4
    grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(C, BLOCK_C), triton.cdiv(Lp, BLOCK_L))
    _hardshrink_avgpool1d_kernel[grid](
        X, OUT, C, L, Lp, KS, S, LAMBDA,
        BLOCK_B, BLOCK_C, BLOCK_L, BLOCK_KS,
        num_warps=4,
    )


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lmbd = float(hardshrink_lambda)
        self.KS = int(kernel_size)
        self.S = int(stride)
        self.C = IC
        self.L = L
        self.Lp = (L - self.KS) // self.S + 1

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((B, self.C, self.Lp), dtype=x.dtype, device=x.device)
        _launch(x, out, self.C, self.L, self.Lp, self.KS, self.S, self.lmbd, x.device)
        return out
