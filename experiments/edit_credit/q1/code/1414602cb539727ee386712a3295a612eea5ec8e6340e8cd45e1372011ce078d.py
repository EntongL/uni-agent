import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    x_ptr,        # (B, C, L)
    out_ptr,      # (B, C, Lout)
    B, C, L, Lout,
    KS, STR, PAD, DIL,
    BLK_L: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_l = tl.program_id(1)

    b = pid_bc // C
    c = pid_bc % C

    offs_l = pid_l * BLK_L + tl.arange(0, BLK_L)
    lmask = offs_l < Lout

    offs_k = tl.arange(0, KS)
    # src[l, k] = l*STR - PAD + DIL*k   (valid pooling, matches nn.MaxPool1d)
    idx = (b * C + c) * L + (offs_l[:, None] * STR - PAD) + DIL * offs_k[None, :]
    m = lmask[:, None] & (idx >= 0) & (idx < L)

    xvals = tl.load(x_ptr + idx, mask=m, other=0.0)
    vals = tl.where(m, tl.sqrt(xvals), float("-inf"))

    pooled = tl.max(vals, axis=1)

    oidx = (b * C + c) * Lout + offs_l
    tl.store(out_ptr + oidx, pooled, mask=lmask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        KS = self.kernel_size
        STR = self.stride
        PAD = self.padding
        DIL = self.dilation
        Lout = (L + 2 * PAD - DIL * (KS - 1) - 1) // STR + 1

        out = torch.empty((B, C, Lout), dtype=x.dtype, device=x.device)

        BLK_L = 16
        grid = (B * C, triton.cdiv(Lout, BLK_L))
        _sqrt_maxpool1d_kernel[grid](
            x, out, B, C, L, Lout, KS, STR, PAD, DIL,
            BLK_L=BLK_L,
        )
        return out
