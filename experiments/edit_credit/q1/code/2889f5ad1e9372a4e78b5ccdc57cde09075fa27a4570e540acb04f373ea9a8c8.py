import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    X, OUT,
    B, C, H, W, Hout, Wout,
    kH, kW, dH, dW, pT, pL, sH, sW,
    NW: tl.constexpr,
    C_T: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_h = tl.program_id(2)

    b = pid_b
    h1 = pid_h * sH
    w1 = pid_w * sW

    # single flat window index 0..NW-1 -> (kh, kw)
    offs_n = tl.arange(0, NW)
    kw = offs_n % kW
    kh = offs_n // kW

    offs_w = tl.arange(0, NW)  # dummy for shape; actual store uses 1D below

    src_w = w1 + kw - pL * dW
    src_h = h1 + kh - pT * dH

    valid = (src_w >= 0) & (src_w < W) & (src_h >= 0) & (src_h < H)

    base = X + b * C * H * W
    src_off = src_h * W + src_w  # [NW]

    # gather min over channels
    acc = tl.full((NW,), float("inf"), dtype=X.dtype.element_ty)
    for c in tl.range(0, C):
        val = tl.load(base + c * (H * W) + src_off, mask=valid, other=float("inf"))
        acc = tl.minimum(acc, val)

    # min over window
    m = tl.min(acc, 0)

    # scalar store
    optr = OUT + b * Hout * Wout + pid_h * Wout + pid_w
    tl.store(optr, m)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(dilation, int):
            dilation = (dilation, dilation)
        if isinstance(padding, int):
            padding = (padding, padding)
        if isinstance(stride, int):
            stride = (stride, stride)
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x):
        B, C, H, W = x.shape
        kH, kW = self.kernel_size
        dH, dW = self.dilation
        pT, pL = self.padding
        sH, sW = self.stride

        Hout = (H + 2 * pT - dH * (kH - 1) - 1) // sH + 1
        Wout = (W + 2 * pL - dW * (kW - 1) - 1) // sW + 1

        out = torch.empty((B, Hout, Wout), device=x.device, dtype=x.dtype)

        NW = triton.next_power_of_2(kH * kW)
        C_T = triton.next_power_of_2(C)

        grid = (B, Wout, Hout)
        _unfold_min_kernel[grid](
            x, out,
            B, C, H, W, Hout, Wout,
            kH, kW, dH, dW, pT, pL, sH, sW,
            NW=NW, C_T=C_T,
        )
        return out
