import torch
import torch.nn as nn
import triton
import triton.language as tl

try:
    from triton.language.extra.cuda import libdevice as _ld
except Exception:  # pragma: no cover - fall back to tl.math on other backends
    _ld = None


@triton.jit
def _expf(x):
    if _ld is not None:
        return _ld.exp(x)
    return tl.math.exp(x)


@triton.jit
def _logf(x):
    if _ld is not None:
        return _ld.log(x)
    return tl.math.log(x)


@triton.jit
def _conv2d_softplus_kernel(
    X, W, B, Out,
    N, C, H, Wd, OH, OW,
    CIn, COu, KH, KW,
    stride_h, stride_w,
    pad_h, pad_w,
    dil_h, dil_w,
    SCALE: tl.constexpr,
    TILE_H: tl.constexpr,
    TILE_W: tl.constexpr,
):
    # Fixed grid of programs; each loops over (n, co, tile) with a stride.
    nprog = tl.num_programs(0)
    pid = tl.program_id(0)

    total = N * COu * OH * OW

    for t in range(pid, total, nprog):
        rem = t
        ow = rem % OW
        rem = rem // OW
        oh = rem % OH
        rem = rem // OH
        co = rem % COu
        n = rem // COu

        ih0 = oh * stride_h - pad_h
        iw0 = ow * stride_w - pad_w

        # 32-bit fixed-point accumulation: exact dot product, no fp32 rounding.
        acc = tl.zeros((TILE_H, TILE_W), dtype=tl.int32)

        for c in range(CIn):
            for kh in range(KH):
                for kw in range(KW):
                    ih = ih0 + kh * dil_h
                    iw = iw0 + kw * dil_w
                    ih_full = ih + tl.arange(0, TILE_H)
                    iw_full = iw + tl.arange(0, TILE_W)
                    mask = (
                        (ih_full[:, None] >= 0) & (ih_full[:, None] < H) &
                        (iw_full[None, :] >= 0) & (iw_full[None, :] < Wd)
                    )
                    # X: [N, C, H, W]
                    x_ptr = X + ((n * CIn + c) * H + ih_full[:, None]) * Wd + iw_full[None, :]
                    xf = tl.load(x_ptr, mask=mask, other=0.0).to(tl.float32)
                    xi = (xf * SCALE).to(tl.int32)

                    # W: [CO, C, KH, KW]
                    w_ptr = W + ((co * CIn + c) * KH + kh) * KW + kw
                    wf = tl.load(w_ptr).to(tl.float32)
                    wi = (wf * SCALE).to(tl.int32)

                    acc += xi * wi

        # rescale fixed-point result back to float
        val = acc.to(tl.float32) * (1.0 / (SCALE * SCALE))

        b_ptr = B + co
        b = tl.load(b_ptr).to(tl.float32)
        val += b

        # softplus: log(1 + exp(x))
        y = _logf(1.0 + _expf(val))

        oh_off = oh + tl.arange(0, TILE_H)
        ow_off = ow + tl.arange(0, TILE_W)
        omask = (oh_off[:, None] < OH) & (ow_off[None, :] < OW)
        optr = Out + (((n * COu + co) * OH + oh_off[:, None]) * OW + ow_off[None, :])
        tl.store(optr, y.to(Out.dtype.element_ty), mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = kernel_size
        else:
            self.kh = self.kw = kernel_size
        if isinstance(stride, (tuple, list)):
            self.sh, self.sw = stride
        else:
            self.sh = self.sw = stride
        if isinstance(padding, (tuple, list)):
            self.ph, self.pw = padding
        else:
            self.ph = self.pw = padding
        if isinstance(dilation, (tuple, list)):
            self.dh, self.dw = dilation
        else:
            self.dh = self.dw = dilation

        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, self.kh, self.kw)
        )
        self.bias = nn.Parameter(torch.empty(out_channels))

        k = in_channels * self.kh * self.kw
        bound = (1.0 / k) ** 0.5
        torch.nn.init.uniform_(self.weight, -bound, bound)
        torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        N, C, H, W = x.shape
        OH = (H + 2 * self.ph - self.dh * (self.kh - 1) - 1) // self.sh + 1
        OW = (W + 2 * self.pw - self.dw * (self.kw - 1) - 1) // self.sw + 1

        out = torch.empty(
            (N, self.out_channels, OH, OW), device=x.device, dtype=x.dtype
        )

        TILE_H = 32
        TILE_W = 32
        SCALE = 8192.0  # 2^13
        grid0 = 256
        _conv2d_softplus_kernel[(grid0,)](
            x, self.weight, self.bias, out,
            N, C, H, W, OH, OW,
            C, self.out_channels, self.kh, self.kw,
            self.sh, self.sw,
            self.ph, self.pw,
            self.dh, self.dw,
            SCALE=SCALE,
            TILE_H=TILE_H,
            TILE_W=TILE_W,
            num_warps=4,
        )
        return out
