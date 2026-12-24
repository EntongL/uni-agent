import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    # input dims
    N, C, H, W,
    # output spatial dims
    OH, OW,
    # input strides
    sxn, sxc, sxh, sxw,
    # weight strides
    swn, swc, swh, sww,
    # output strides
    son, soc, soh, sow,
    # padding
    pad_w, pad_h,
    # scalar fill value for padded border cells
    value,
    # loop tile size
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    total = N * C * OH * OW
    offs = pid * TILE + tl.arange(0, TILE)
    mask = offs < total

    # decompose flat index into (n, c, oh, ow) of the OUTPUT tensor
    t = offs % OW
    ow = t
    t = (offs // OW) % OH
    oh = t
    t = (offs // (OW * OH)) % C
    c = t
    n = offs // (OW * OH * C)

    # input spatial coords for the interior (valid) region
    ih = oh - pad_h
    iw = ow - pad_w
    interior = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    base_w = n * swn + c * swc + oh * swh + ow * sww
    base_o = n * son + c * soc + oh * soh + ow * sow
    base_x = n * sxn + c * sxc + ih * sxh + iw * sxw

    # weight is always in range for every output cell
    wgt = tl.load(w_ptr + base_w, mask=mask, other=0.0)
    # x is only loaded for interior cells (ih, iw clamped >= 0)
    x = tl.load(x_ptr + base_x, mask=mask & interior, other=0.0)

    # out = padded * (1 + weight); padded == x for interior, == value for border
    inner = x * (1.0 + wgt)
    fill = value * (1.0 + wgt)
    out = tl.where(interior, inner, fill)
    tl.store(out_ptr + base_o, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        pw = self.pad_width
        ph = self.pad_height
        OH = H + 2 * ph
        OW = W + 2 * pw
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        val = float(self.value)

        tile = 32
        grid = (triton.cdiv(N * C * OH * OW, tile),)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            N, C, H, W,
            OH, OW,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            self.weight.stride(0), self.weight.stride(1), self.weight.stride(2), self.weight.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            pw, ph,
            val,
            tile,
        )
        return out
