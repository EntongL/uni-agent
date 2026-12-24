import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(inp, out,
                   H, W, H_out, W_out,
                   sH, sW, pH, pW,
                   C: tl.constexpr, kH: tl.constexpr, kW: tl.constexpr,
                   BLOCK_N: tl.constexpr):
    # one program handles a 2D tile of spatial (r, c) positions
    r0 = tl.program_id(0)
    c0 = tl.program_id(1)
    n = tl.program_id(2)

    r = r0 * BLOCK_N + tl.arange(0, BLOCK_N)
    c = c0 * BLOCK_N + tl.arange(0, BLOCK_N)

    rr = tl.arange(0, kH)
    cc = tl.arange(0, kW)

    # padded input coordinates for this (r,c) tile, shape (BLOCK_N, kH, kW)
    h = r[:, None, None] * sH + rr[None, :, None] - pH
    w = c[:, None, None] * sW + cc[None, None, :] - pW

    inb = (h >= 0) & (h < H) & (w >= 0) & (w < W)
    h = tl.maximum(h, 0)
    w = tl.maximum(w, 0)

    # channel block: c + i*kH*kW  -> (C, BLOCK_N)
    i = tl.arange(0, C)
    flat = (c[None, :] + i[:, None] * kH * kW)

    # gather input values: value[n, c, h, w] -> (C, BLOCK_N, kH, kW)
    ptr = inp + n * C * H * W + flat[:, None, None] * H * W + h * W + w
    vals = tl.load(ptr, mask=inb, other=0.0)  # (C, BLOCK_N, kH, kW)

    # transpose to (BLOCK_N, C, kH, kW)
    vals = tl.trans(vals, (1, 0, 2, 3))

    # output offset: n*(C*kH*kW) + r*(C*kH*kW) + c*C + i*kH*kW + rr*kW + cc
    off = (n * (C * kH * kW) + r[:, None, None, None] * (C * kH * kW)
           + c[None, :, None, None] * C
           + i[None, None, :, None] * (kH * kW)
           + rr[None, None, :, None] * kW
           + cc[None, None, None, :])

    optr = out + off
    omask = (r[:, None, None, None] < H_out) & (c[None, :, None, None] < W_out)
    tl.store(optr, vals, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        inp = input_tensor
        N, C, H, W = inp.shape
        kH = kW = self.kernel_size
        sH = sW = self.stride
        pH = pW = self.padding

        H_out = (H + 2 * pH - kH) // sH + 1
        W_out = (W + 2 * pW - kW) // sW + 1

        out = torch.empty((N, C * kH * kW, H_out * W_out),
                          device=inp.device, dtype=inp.dtype)

        BLOCK_N = 16
        grid = (triton.cdiv(H_out, BLOCK_N), triton.cdiv(W_out, BLOCK_N), N)
        _unfold_kernel[grid](inp, out,
                             H, W, H_out, W_out,
                             sH, sW, pH, pW,
                             C=C, kH=kH, kW=kW,
                             BLOCK_N=BLOCK_N)
        return out
