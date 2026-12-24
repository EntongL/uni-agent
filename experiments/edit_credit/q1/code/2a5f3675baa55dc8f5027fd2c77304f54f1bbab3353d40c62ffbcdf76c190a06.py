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
    JBLOCK: tl.constexpr,
    NEG_INF,
):
    pid = tl.program_id(0)
    n_ow = tl.cdiv(OW, JBLOCK)
    j0 = (pid % n_ow) * JBLOCK
    t = pid // n_ow
    i = t % OH
    b = t // OH
    c = b % C
    b = b // C

    # j vector driven by arange so the load/store pointer offsets are arange-tensors
    jj = tl.arange(0, JBLOCK)
    j = j0 + jj

    # padded source row (scalar) and column base (scalar)
    isrc = i * sH - pH
    js = j0 * sW - pW

    # scalar pointer base for (b, c, isrc, js)
    base = b * CSTRIDE + c * HSTRIDE + isrc * WSTRIDE + js

    acc = tl.full([JBLOCK], NEG_INF, dtype=x_ptr.dtype.element_ty)

    for kh in tl.range(0, kH):
        rs = isrc + kh * dH
        rvalid = (rs >= 0) & (rs < H)
        for kw in tl.range(0, kW):
            # elementwise padded column coordinate (tensor)
            cs = js + kw * dW + jj * sW
            cvalid = (cs >= 0) & (cs < W)
            valid = cvalid & rvalid
            ptr = base + kh * (dH * WSTRIDE) + kw * (dW * WSTRIDE) + jj * sW * WSTRIDE
            val = tl.load(ptr, mask=valid, other=NEG_INF)
            acc = tl.maximum(acc, -val)

    out_val = -acc
    optr = b * OCHSTRIDE + c * OHSTRIDE + i * OWSTRIDE + j
    tl.store(optr, out_val, mask=j < OW)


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

        JBLOCK = 16
        n_ow = triton.cdiv(OW, JBLOCK)
        grid = (B * C * OH * n_ow,)

        _unfold_min_kernel[grid](
            x, out,
            B, C, H, W, OH, OW,
            self.kH, self.kW, self.dH, self.dW, self.pH, self.pW, self.sH, self.sW,
            C * H * W, H * W, W,
            C * OH * OW, OH * OW, OW,
            JBLOCK,
            float("-inf"),
        )
        return out
