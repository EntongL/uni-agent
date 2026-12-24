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

    oi0 = ti * BM
    oj0 = tj * BS

    ois = oi0 + tl.arange(0, BM)
    ojs = oj0 + tl.arange(0, BS)

    oh = 2 * ois
    ow = 2 * ojs

    stride_nc = H * W
    base = X + n * stride_nc + c * stride_nc

    p00 = base + (oh[:, None] * W + ow[None, :])
    p10 = p00 + W
    p01 = p00 + 1
    p11 = p00 + W + 1

    m_i = (ois[:, None] < Hout) & (oh[:, None] < H)
    m_j = (ojs[None, :] < Wout) & (ow[None, :] < W)
    m = m_i & m_j

    r00 = tl.load(p00, mask=m, other=0.0)
    r10 = tl.load(p10, mask=m, other=0.0)
    r01 = tl.load(p01, mask=m, other=0.0)
    r11 = tl.load(p11, mask=m, other=0.0)

    r00 = tl.maximum(r00, 0.0)
    r10 = tl.maximum(r10, 0.0)
    r01 = tl.maximum(r01, 0.0)
    r11 = tl.maximum(r11, 0.0)

    val = (r00 + r10 + r01 + r11) * 0.25

    stride_no = Hout * Wout
    obase = OUT + n * stride_no + c * stride_no
    oaddr = obase + (ois[:, None] * Wout + ojs[None, :])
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
