import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fill_full_kernel(
    out_ptr, son, soc, soh, sow,
    N, C, OH, OW,
    value,
    TILE: tl.constexpr,
):
    # fill the whole output tensor with the scalar pad value
    pid = tl.program_id(0)
    total = N * C * OH * OW
    offs = pid * TILE + tl.arange(0, TILE)
    mask = offs < total
    t = offs % OW
    ow = t
    t = (offs // OW) % OH
    oh = t
    t = (offs // (OW * OH)) % C
    c = t
    n = offs // (OW * OH * C)
    addr = n * son + c * soc + oh * soh + ow * sow
    tl.store(out_ptr + addr, tl.full((TILE,), value, out_ptr.dtype.element_ty), mask=mask)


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
    # loop tile size
    TILE: tl.constexpr,
):
    # compute the interior (valid) region: out = x * (1 + weight)
    pid = tl.program_id(0)
    total = N * C * H * W
    offs = pid * TILE + tl.arange(0, TILE)
    mask = offs < total

    # decompose flat index into (n, c, h, w) of the INPUT tensor
    t = offs % W
    w = t
    t = (offs // W) % H
    h = t
    t = (offs // (W * H)) % C
    c = t
    n = offs // (W * H * C)

    # output spatial coords (valid region)
    oh = h + pad_h
    ow = w + pad_w

    base_x = n * sxn + c * sxc + h * sxh + w * sxw
    base_w = n * swn + c * swc + oh * swh + ow * sww
    base_o = n * son + c * soc + oh * soh + ow * sow

    x = tl.load(x_ptr + base_x, mask=mask, other=0.0)
    wgt = tl.load(w_ptr + base_w, mask=mask, other=0.0)
    out = x * (1.0 + wgt)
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

        # 1) fill the whole output with the pad value (border cells stay here,
        #    interior cells get overwritten in step 2)
        total_cells = N * C * OH * OW
        tile0 = 64
        grid0 = (triton.cdiv(total_cells, tile0),)
        _fill_full_kernel[grid0](
            out,
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            N, C, OH, OW,
            val,
            tile0,
        )

        # 2) compute the interior (valid) region
        tile1 = 32
        grid1 = (triton.cdiv(N * C * H * W, tile1),)
        _pad_addcmul_kernel[grid1](
            x, self.weight, out,
            N, C, H, W,
            OH, OW,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            self.weight.stride(0), self.weight.stride(1), self.weight.stride(2), self.weight.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            pw, ph,
            tile1,
        )
        return out
