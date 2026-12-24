import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


# erf approximation coefficients (Abramowitz & Stegun 7.1.26)
_C0 = 1.0
_C1 = 0.254829592
_C2 = -0.284496736
_C3 = 1.421413741
_C4 = -1.453152027
_C5 = 0.711424274
_R = 0.3275911


@triton.jit
def _erf(x):
    # sign-preserving
    ax = tl.abs(x)
    # Abramowitz & Stegun polynomial for |x|
    t = 1.0 / (1.0 + _R * ax)
    y = 1.0 - (((((_C5 * t + _C4) * t) + _C3) * t + _C2) * t + _C1) * t * tl.exp(-ax * ax)
    return tl.where(x < 0, -y, y)


@triton.jit
def _conv1d_erf_kernel(
    X,          # [B, IC, W]  erf input
    W,          # [OC, IC, K]
    BIAS,       # [OC, 1]
    OUT,        # [B, OC, W]
    B, IC, OC, K, Wd,
    BLK_W: tl.constexpr,
    BLK_OC: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_oc = tl.program_id(2)

    oc0 = pid_oc * BLK_OC
    w0 = pid_w * BLK_W

    oc_idx = oc0 + tl.arange(0, BLK_OC)
    w_idx = w0 + tl.arange(0, BLK_W)

    # output tile: [BLK_OC, BLK_W]
    acc = tl.zeros((BLK_OC, BLK_W), dtype=OUT.dtype.element_ty)

    ic = tl.arange(0, 16)  # IC padded to 16

    for k in range(0, K):
        in_pos = w_idx - (K - 1 - k)   # gather position for each tap
        for ic0 in tl.range(0, IC, 1):
            in_mask = (in_pos >= 0) & (in_pos < Wd) & (ic < IC)
            xm = tl.load(X + pid_b * IC * Wd + ic0 * Wd + in_pos, mask=in_mask, other=0.0)
            xe = _erf(xm)
            wm = tl.load(W + oc_idx * IC * K + ic0 * K + k, mask=(ic_idx < OC), other=0.0)
            acc += xe[:, None] * wm[None, :]

    bias = tl.load(BIAS + oc_idx, mask=(oc_idx < OC), other=0.0)
    acc += bias[:, None]

    out_mask = (oc_idx < OC)[:, None] & (w_idx < Wd)[None, :]
    tl.store(OUT + pid_b * OC * Wd + oc_idx[:, None] * Wd + w_idx[None, :], acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        x = x.contiguous()
        B, IC, Wd = x.shape
        OC = self.out_channels
        K = self.kernel_size
        S = self.stride

        weight = self.conv1d.weight.contiguous()
        bias = self.bias.contiguous()

        if S == 1:
            out = torch.empty((B, OC, Wd), dtype=x.dtype, device=x.device)
            BLK_W = 32
            BLK_OC = 8
            grid = (triton.cdiv(Wd, BLK_W), B, triton.cdiv(OC, BLK_OC))
            _conv1d_erf_kernel[grid](
                x, weight, bias, out,
                B, IC, OC, K, Wd,
                BLK_W=BLK_W, BLK_OC=BLK_OC,
            )
            return out
        else:
            x_e = torch.erf(x)
            conv = self.conv1d(x_e)
            return conv + self.bias
