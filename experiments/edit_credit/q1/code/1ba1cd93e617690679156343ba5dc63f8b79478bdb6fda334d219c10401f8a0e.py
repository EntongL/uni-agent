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

    # input-plane top-left of the 2x-expanded tile
    ih0 = 2 * (ti * BM)
    iw0 = 2 * (tj * BS)

    # load contiguous input tile of shape [2*BM, 2*BS] from plane (n,c)
    rh = ih0 + tl.arange(0, 2 * BM)
    rw = iw0 + tl.arange(0, 2 * BS)

    stride_nc = C * H * W
    plane = X + n * stride_nc + c * (H * W)

    ptrs = plane + rh[:, None] * W + rw[None, :]
    mh = (rh < H)[:, None]
    mw = (rw < W)[None, :]
    mload = mh & mw

    tile = tl.load(ptrs, mask=mload, other=0.0)
    tile = tl.maximum(tile, 0.0)

    # reshape [2*BM, 2*BS] -> [BM, 2, BS, 2]; average over the two inner axes
    tile = tl.reshape(tile, (BM, 2, BS, 2))
    val4 = tl.sum(tile, axis=3)      # [BM, 2, BS]
    val = tl.sum(val4, axis=1) * 0.25  # [BM, BS]

    # store output tile [BM, BS] at (ti*BM, tj*BS) in plane (n,c)
    ois = ti * BM + tl.arange(0, BM)
    ojs = tj * BS + tl.arange(0, BS)
    mo = (ois < Hout)[:, None] & (ojs < Wout)[None, :]

    stride_no = C * Hout * Wout
    obase = OUT + n * stride_no + c * (Hout * Wout)
    oaddr = obase + ois[:, None] * Wout + ojs[None, :]
    tl.store(oaddr, val, mask=mo)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        Hout = H // 2
        Wout = W // 2

        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        BM = 2
        BS = 4

        NTI = triton.cdiv(Hout, BM)
        NTJ = triton.cdiv(Wout, BS)

        grid = (N, C, NTI * NTJ)

        _relu_avgpool2d_kernel[grid](
            x, out, N, C, H, W,
            Hout, Wout, NTJ,
            BM=BM, BS=BS,
        )
        return out
