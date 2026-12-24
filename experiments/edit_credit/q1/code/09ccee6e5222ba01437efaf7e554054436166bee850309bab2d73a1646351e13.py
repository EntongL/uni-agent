import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    x_ptr, out_ptr,
    C, H, W,
    kH_c, kW_c, L, W_out,
    ds, ph, pw, sh, sw,
    BT: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_b = tl.program_id(1)
    b = pid_b
    t0 = pid_t * BT
    offs_t = t0 + tl.arange(0, BT)
    offs_t = tl.where(offs_t < L, offs_t, 0)
    tvalid = (t0 + tl.arange(0, BT)) < L

    ho = offs_t // W_out
    wo = offs_t % W_out
    shs = ho * sh - ph
    sws = wo * sw - pw
    mrow = ho * W_out + wo

    offs_kh = tl.arange(0, kH_c)
    offs_kw = tl.arange(0, kW_c)

    x_base = x_ptr + b * (C * H * W)
    out_base = out_ptr + b * (C * kH_c * kW_c * L)

    for c in tl.range(0, C):
        cb = x_base + c * (H * W)
        for kh in tl.range(0, kH_c):
            shv = shs + kh * ds
            inH = (shv >= 0) & (shv < H)
            xrow = cb + shv * W
            for kw in tl.range(0, kW_c):
                swv = sws + kw * ds
                inW = (swv >= 0) & (swv < W)
                ok = tvalid & inH & inW
                # load X[c, shv, swv + offs_kw*ds] for all bt and all kq: (kW, BT)
                val = tl.load(
                    xrow[:, None] + (swv + offs_kw[None, :] * ds)[None, :],
                    mask=ok[:, None] & ((swv + offs_kw[None, :] * ds) >= 0)[:, None] & ((swv + offs_kw[None, :] * ds) < W)[:, None],
                    other=0.0,
                )
                val = tl.maximum(val, 0.0)
                val2 = tl.reshape(val, (kW_c, BT))
                vt = tl.trans(val2)  # (BT, kW): vt[bt, kq] = val[kq, bt]
                col = (c * kH_c + kh) * kW_c + kw
                tl.store(
                    out_base + col * L + mrow[:, None] + offs_kw[None, :] * W_out,
                    vt,
                    mask=tvalid[:, None],
                )


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        B, C, H, W = x.shape
        ks = self.kernel_size
        ds = self.dilation
        ph = pw = self.padding
        sh = sw = self.stride
        kH = kW = ks
        H_out = (H + 2 * ph - ds * (kH - 1) - 1) // sh + 1
        W_out = (W + 2 * pw - ds * (kW - 1) - 1) // sw + 1
        L = H_out * W_out
        out = torch.empty((B, C * kH * kW, L), device=x.device, dtype=x.dtype)

        BT = 16
        grid = (triton.cdiv(L, BT), B)
        _relu_unfold_kernel[grid](
            x, out,
            C, H, W,
            kH, kW, L, W_out,
            ds, ph, pw, sh, sw,
            BT=BT,
        )
        return out
