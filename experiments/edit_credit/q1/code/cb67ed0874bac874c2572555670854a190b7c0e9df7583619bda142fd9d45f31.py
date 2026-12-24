import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(
    X, OUT,
    N, C, H, W,
    Hout, Wout,
    NTJ,
    BM: tl.constexpr,
    BS: tl.constexpr,
):
    # axis0 = n, axis1 = c, axis2 = flat output tile over (tile_i, tile_j)
    n = tl.program_id(0)
    c = tl.program_id(1)
    flat = tl.program_id(2)

    tj = flat % NTJ          # which w-tile
    ti = flat // NTJ         # which h-tile

    ois = ti * BM + tl.arange(0, BM)
    ojs = tj * BS + tl.arange(0, BS)

    oh = 2 * ois
    ow = 2 * ojs

    stride_nc = C * H * W
    plane = X + n * stride_nc + c * (H * W)

    # top-left corner of each 2x2 block, shape [BM, BS]
    p00 = plane + oh[:, None] * W + ow[None, :]
    p01 = p00 + 1
    p10 = p00 + W
    p11 = p00 + W + 1

    # validity: output in-bounds AND all 4 input taps in-bounds
    mi = (ois < Hout) & ((oh + 1) < H)
    mj = (ojs < Wout) & ((ow + 1) < W)
    m = mi[:, None] & mj[None, :]

    r00 = tl.load(p00, mask=m, other=0.0)
    r01 = tl.load(p01, mask=m, other=0.0)
    r10 = tl.load(p10, mask=m, other=0.0)
    r11 = tl.load(p11, mask=m, other=0.0)

    val = (
        tl.maximum(r00, 0.0)
        + tl.maximum(r01, 0.0)
        + tl.maximum(r10, 0.0)
        + tl.maximum(r11, 0.0)
    ) * 0.25

    stride_no = C * Hout * Wout
    obase = OUT + n * stride_no + c * (Hout * Wout)
    oaddr = obase + ois[:, None] * Wout + ojs[None, :]
    tl.store(oaddr, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        Hout = H // 2
        Wout = W // 2

        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        # tile small enough that 2*BS <= W and 2*BM <= H for the reference shape,
        # while masking keeps odd / larger shapes safe.
        BM = 2
        BS = 2

        NTI = triton.cdiv(Hout, BM)
        NTJ = triton.cdiv(Wout, BS)

        grid = (N, C, NTI * NTJ)

        _relu_avgpool2d_kernel[grid](
            x, out, N, C, H, W,
            Hout, Wout, NTJ,
            BM=BM, BS=BS,
        )
        return out
