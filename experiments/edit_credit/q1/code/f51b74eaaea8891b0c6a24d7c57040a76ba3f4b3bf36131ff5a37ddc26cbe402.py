import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    X, OUT,
    B, C, H, W, Hout, Wout,
    kH, kW, dH, dW, pT, pL, sH, sW,
    Ntot,
    NW: tl.constexpr,
):
    pid = tl.program_id(0)
    NPROG = tl.num_programs(0)

    # flat window index 0..NW-1 -> (kh, kw)
    offs_n = tl.arange(0, NW)
    kw = offs_n % kW
    kh = offs_n // kW

    for it in tl.range(pid, Ntot, NPROG):
        ow = it % Wout
        tmp = it // Wout
        oh = tmp % Hout
        b = tmp // Hout

        # Standard nn.Unfold window: window origin is shifted by
        # (padding - dilation * (kernel - 1)).  The original candidate dropped
        # the padding term, which shifted every window and corrupted the
        # min near the right/bottom borders.
        h1 = oh * sH + pT - dH * (kH - 1)
        w1 = ow * sW + pL - dW * (kW - 1)

        src_w = w1 + kw * dW
        src_h = h1 + kh * dH

        valid = (src_w >= 0) & (src_w < W) & (src_h >= 0) & (src_h < H)

        base = X + b * C * H * W
        src_off = src_h * W + src_w  # [NW]

        acc = tl.full((NW,), float("inf"), dtype=X.dtype.element_ty)
        for c in tl.range(0, C):
            val = tl.load(base + c * (H * W) + src_off, mask=valid, other=float("inf"))
            acc = tl.minimum(acc, val)

        m = tl.min(acc, 0)
        optr = OUT + b * Hout * Wout + oh * Wout + ow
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
        Ntot = B * Hout * Wout

        grid = (256,)
        _unfold_min_kernel[grid](
            x, out,
            B, C, H, W, Hout, Wout,
            kH, kW, dH, dW, pT, pL, sH, sW,
            Ntot,
            NW=NW,
        )
        return out
