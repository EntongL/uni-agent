import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(
    X, OUT,
    N, C, H, W,
    BM: tl.constexpr,
    BS: tl.constexpr,
):
    # each program handles one spatial output tile [BM, BS] for one (n, c)
    n = tl.program_id(0)
    c = tl.program_id(1)
    oi0 = tl.program_id(2)  # output h tile start
    oj0 = tl.program_id(3)  # output w tile start

    Hout = H // 2
    Wout = W // 2

    # output tile coordinate ranges
    ois = oi0 * BM + tl.arange(0, BM)
    ojs = oj0 * BS + tl.arange(0, BS)

    oh = 2 * ois
    ow = 2 * ojs

    # base pointer for this (n, c)
    # X layout: (N, C, H, W) contiguous
    stride_nc = H * W
    base = X + n * stride_nc + c * stride_nc

    # gather 2x2 neighbors via pointer arithmetic, avoid 4D index product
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

    # OUT layout: (N, C, Hout, Wout)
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

        def grid():
            return (
                N,
                C,
                triton.cdiv(Hout, BM),
                triton.cdiv(Wout, BS),
            )

        _relu_avgpool2d_kernel[grid](
            x, out, N, C, H, W,
            BM=BM, BS=BS,
        )
        return out
