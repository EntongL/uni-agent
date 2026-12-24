import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    x_ptr,          # [B, C, H, W]
    out_ptr,        # [B, C, OH, OW]
    B, C, H, W, OH, OW,
    kH, kW, dH, dW, pH, pW, sH, sW,
    CSTRIDE, HSTRIDE, WSTRIDE,
    OCHSTRIDE, OHSTRIDE, OWSTRIDE,
    KSIZE: tl.constexpr,
    NEG_INF,
):
    pid = tl.program_id(0)
    j = pid % OW
    t = pid // OW
    i = t % OH
    b = t // OH
    c = b % C
    b = b // C

    # padded source coords for this output position (scalars)
    rs0 = i * sH - pH
    cs0 = j * sW - pW

    # scalar pointer base; load = base + arange so the pointer is a plain base+arange
    base = b * CSTRIDE + c * HSTRIDE + rs0 * WSTRIDE + cs0 * WSTRIDE

    idx = tl.arange(0, KSIZE)
    acc = tl.full([KSIZE], NEG_INF, dtype=x_ptr.dtype.element_ty)

    # unrolled over the receptive field (KSIZE == kH * kW at compile time)
    for kk in range(KSIZE):
        kh = kk // kW
        kw = kk % kW
        rs = rs0 + kh * dH
        cs = cs0 + kw * dW
        valid = (rs >= 0) & (rs < H) & (cs >= 0) & (cs < W)
        off = kk * WSTRIDE + kh * (dH * WSTRIDE) + kw * (dW * WSTRIDE)
        ptr = base + off + idx * WSTRIDE
        val = tl.load(ptr, mask=valid, other=NEG_INF)
        acc = tl.maximum(acc, -val)

    out_val = -tl.max(acc)
    optr = b * OCHSTRIDE + c * OHSTRIDE + i * OWSTRIDE + j
    tl.store(optr, out_val)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kH = int(kernel_size[0])
        self.kW = int(kernel_size[1])
        self.dH = int(dilation[0])
        self.dW = int(dilation[1])
        self.pH = int(padding[0])
        self.pW = int(padding[1])
        self.sH = int(stride[0])
        self.sW = int(stride[1])

    def forward(self, x):
        B, C, H, W = x.shape
        OH = (H + 2 * self.pH - self.dH * (self.kH - 1) - 1) // self.sH + 1
        OW = (W + 2 * self.pW - self.dW * (self.kW - 1) - 1) // self.sW + 1

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        x = x.contiguous()
        out = out.contiguous()

        KSIZE = self.kH * self.kW
        grid = (B * C * OH * OW,)

        _unfold_min_kernel[grid](
            x, out,
            B, C, H, W, OH, OW,
            self.kH, self.kW, self.dH, self.dW, self.pH, self.pW, self.sH, self.sW,
            C * H * W, H * W, W,
            C * OH * OW, OH * OW, OW,
            KSIZE,
            float("-inf"),
        )
        return out
