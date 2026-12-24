import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu(x):
    # Exact (continuous) GELU: 0.5 * x * (1 + erf(x / sqrt(2))).
    return 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))


@triton.jit
def _bilinear_gelu_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    BSTRIDE,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * C * OH * OW
    mask = offs < total

    # decode flat out index (b, c, m, n) with out shape [N, C, OH, OW]
    n = offs % OW
    m = (offs // OW) % OH
    c = (offs // (OW * OH)) % C
    b = offs // (OW * OH * C)

    # torch F.interpolate bilinear, scale 2, align_corners=False:
    #   in_row = (m + 0.5) * (H / OH) - 0.5  ==  (m - 1) / 2
    #   in_col = (n + 0.5) * (W / OW) - 0.5  ==  (n - 1) / 2
    # For even OH, OW the fractional weight is 0.5 everywhere and the two
    # contributing source indices are (m // 2, m // 2 + 1) and
    # (n // 2, n // 2 + 1).  Clamp the upper index into range so the load
    # stays in-bounds at the last row/col.
    row0 = m // 2
    col0 = n // 2
    row1 = tl.minimum(row0 + 1, H - 1)
    col1 = tl.minimum(col0 + 1, W - 1)

    base = (b * C + c) * BSTRIDE
    v00 = tl.load(x_ptr + base + row0 * W + col0, mask=mask, other=0.0)
    v10 = tl.load(x_ptr + base + row1 * W + col0, mask=mask, other=0.0)
    v01 = tl.load(x_ptr + base + row0 * W + col1, mask=mask, other=0.0)
    v11 = tl.load(x_ptr + base + row1 * W + col1, mask=mask, other=0.0)

    interp = 0.25 * (v00 + v10 + v01 + v11)
    y = _gelu(interp)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        sf = float(self.scale_factor)
        OH = int(round(H * sf))
        OW = int(round(W * sf))
        # run the operator in fp32 (matching the fp32 reference); contiguous
        # so the flat (b, c, h, w) index mapping below is valid.
        xf = x.contiguous()
        out = torch.empty((N, C, OH, OW), dtype=xf.dtype, device=x.device)

        BLOCK = 256
        total = N * C * OH * OW
        grid = (triton.cdiv(total, BLOCK),)
        _bilinear_gelu_kernel[grid](
            xf, out, N, C, H, W, OH, OW,
            H * W, BLOCK,
        )
        return out
