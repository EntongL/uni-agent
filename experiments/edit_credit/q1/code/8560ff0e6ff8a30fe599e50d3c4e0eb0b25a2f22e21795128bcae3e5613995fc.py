import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_clamp_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C_in, H, W,
    C_out, Kh, Kw,
    H_out, W_out,
    s_h, s_w,
    p_h, p_w,
    d_h, d_w,
    HAS_BIAS: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_oc = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    oh0 = pid_oh * BLOCK_H
    ow0 = pid_ow * BLOCK_W

    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)

    out_mask_h = (oh0 + offs_h) < H_out
    out_mask_w = (ow0 + offs_w) < W_out
    out_mask = out_mask_h[:, None] & out_mask_w[None, :]

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)

    x_n_base = x_ptr + pid_n.to(tl.int64) * (C_in * H * W)
    w_oc_base = w_ptr + pid_oc.to(tl.int64) * (C_in * Kh * Kw)

    for ic in tl.range(0, C_in):
        x_ic_base = x_n_base + ic * (H * W)
        w_ic_base = w_oc_base + ic * (Kh * Kw)
        for kh in tl.range(0, Kh):
            ih0 = oh0 * s_h - p_h + kh * d_h
            w_kh_base = w_ic_base + kh * Kw
            for kw in tl.range(0, Kw):
                iw0 = ow0 * s_w - p_w + kw * d_w
                # input coordinate vectors
                ih = ih0 + offs_h * s_h          # (BLOCK_H,)
                iw = iw0 + offs_w * s_w          # (BLOCK_W,)
                mh = (ih >= 0) & (ih < H)
                mw = (iw >= 0) & (iw < W)
                in_mask = mh[:, None] & mw[None, :]
                ptrs = x_ic_base + ih.to(tl.int64)[:, None] * W + iw.to(tl.int64)[None, :]
                xt = tl.load(ptrs, mask=in_mask, other=0.0)
                wsc = tl.load(w_kh_base + kw)
                acc += xt * wsc

    if HAS_BIAS:
        bv = tl.load(b_ptr + pid_oc)
        acc += bv

    acc = tl.clamp(acc, 0.0, 1.0)

    # output offset: out[n, oc, oh, ow], layout (N, C_out, H_out, W_out)
    out_base = out_ptr + pid_n.to(tl.int64) * (C_out * H_out * W_out) \
        + pid_oc.to(tl.int64) * (H_out * W_out)
    out_ptrs = out_base + (oh0 + offs_h).to(tl.int64)[:, None] * W_out + (ow0 + offs_w).to(tl.int64)[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self._in_channels = in_channels
        self._out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self._kh = int(kernel_size[0])
            self._kw = int(kernel_size[1])
        else:
            self._kh = int(kernel_size)
            self._kw = int(kernel_size)
        if isinstance(stride, (tuple, list)):
            self._s_h = int(stride[0]); self._s_w = int(stride[1])
        else:
            self._s_h = int(stride); self._s_w = int(stride)
        if isinstance(padding, (tuple, list)):
            self._p_h = int(padding[0]); self._p_w = int(padding[1])
        else:
            self._p_h = int(padding); self._p_w = int(padding)
        if isinstance(dilation, (tuple, list)):
            self._d_h = int(dilation[0]); self._d_w = int(dilation[1])
        else:
            self._d_h = int(dilation); self._d_w = int(dilation)
        self._has_bias = bool(bias)

    def forward(self, x):
        N, C_in, H, W = x.shape
        C_out = self._out_channels
        Kh, Kw = self._kh, self._kw
        s_h, s_w = self._s_h, self._s_w
        p_h, p_w = self._p_h, self._p_w
        d_h, d_w = self._d_h, self._d_w

        H_out = (H + 2 * p_h - d_h * (Kh - 1) - 1) // s_h + 1
        W_out = (W + 2 * p_w - d_w * (Kw - 1) - 1) // s_w + 1

        weight = self.conv2d.weight
        bias = self.conv2d.bias if self._has_bias else weight

        x = x.contiguous()
        out = torch.empty((N, C_out, H_out, W_out), device=x.device, dtype=x.dtype)

        # choose tile so program count stays comfortably below 65535
        # programs = C_out * N * (H_out/BH) * (W_out/BW)
        # target tile area ~ enough to keep grid small but tile register-safe
        BH = 32
        BW = 32
        # grow tiles until grid <= 32768
        while True:
            nh_t = (H_out + BH - 1) // BH
            nw_t = (W_out + BW - 1) // BW
            nprog = C_out * N * nh_t * nw_t
            if nprog <= 32768 or (BH >= 64 and BW >= 64):
                break
            # enlarge the smaller spatial dim
            if BH <= BW:
                BH = min(BH * 2, 128)
            else:
                BW = min(BW * 2, 128)
            if BH > 128 and BW > 128:
                break

        nh_t = (H_out + BH - 1) // BH
        nw_t = (W_out + BW - 1) // BW

        grid = (C_out, N, nh_t, nw_t)
        _conv2d_clamp_kernel[grid](
            x, weight, bias, out,
            N, C_in, H, W,
            C_out, Kh, Kw,
            H_out, W_out,
            s_h, s_w,
            p_h, p_w,
            d_h, d_w,
            HAS_BIAS=self._has_bias,
            BLOCK_H=BH, BLOCK_W=BW,
        )
        return out
