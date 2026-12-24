import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    X, OUT,
    B, C, H, W, Hout, Wout,
    kH, kW, dH, dW, pT, pL, sH, sW,
    C_T: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_h = tl.program_id(2)

    b = pid_b
    h1 = pid_h * sH
    w1 = pid_w * sW

    offs_w = tl.arange(0, BLOCK_W)
    offs_h = tl.arange(0, BLOCK_H)
    offs_c = tl.arange(0, C_T)

    # 2D window of (kh, kw); tile layout [kW, kH]
    offs_kw = tl.arange(0, BLOCK_W)
    offs_kh = tl.arange(0, BLOCK_H)
    kw_mask = offs_kw < kW
    kh_mask = offs_kh < kH

    # output pixel coords, tile [kW, kH]
    src_w = w1 + offs_w[None, :] + (offs_kw[:, None] - pL) * dW
    src_h = h1 + offs_h[None, :] + (offs_kh[:, None] - pT) * dH

    # valid source coords & in-bounds
    valid = (src_w >= 0) & (src_w < W) & (src_h >= 0) & (src_h < H) & kw_mask[:, None] & kh_mask[None, :]

    base = X + b * C * H * W
    ptrs = base + offs_c[:, None, None] * (H * W) + src_h[None, :, :] * W + src_w[None, :, :]

    acc = tl.full((BLOCK_W, BLOCK_H), float("inf"), dtype=X.dtype.element_ty)
    for c in tl.range(0, C):
        val = tl.load(ptrs + c * (H * W), mask=valid, other=float("inf"))
        acc = tl.minimum(acc, val)

    optr = OUT + b * Hout * Wout + pid_h * Wout + offs_w
    tl.store(optr, acc, mask=offs_w < Wout)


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

        C_T = triton.next_power_of_2(C)
        BLOCK_H = triton.next_power_of_2(kH)
        BLOCK_W = triton.next_power_of_2(kW)

        grid = (B, Wout, Hout)
        _unfold_min_kernel[grid](
            x, out,
            B, C, H, W, Hout, Wout,
            kH, kW, dH, dW, pT, pL, sH, sW,
            C_T=C_T,
            BLOCK_W=BLOCK_W, BLOCK_H=BLOCK_H,
        )
        return out
