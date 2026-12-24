import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bucketize_kernel(Xp, Yp, Bp, Op,
                      total, realBL,
                      BL: tl.constexpr,
                      TILE_E: tl.constexpr):
    pid = tl.program_id(0)
    offs_e = pid * TILE_E + tl.arange(0, TILE_E)
    mask_e = offs_e < total
    xv = tl.load(Xp + offs_e, mask=mask_e, other=0.0)
    yv = tl.load(Yp + offs_e, mask=mask_e, other=0.0)
    v = xv - yv
    offs_b = tl.arange(0, BL)
    mask_b = offs_b < realBL
    bv = tl.load(Bp + offs_b, mask=mask_b, other=float('inf'))  # [BL]; inf so b<=v false
    v_2d = v[:, tl.newaxis]          # [TILE_E, 1]
    b_2d = bv[tl.newaxis, :]         # [1, BL]
    cmp = (b_2d <= v_2d)             # [TILE_E, BL]
    idx = tl.sum(cmp.to(tl.int32), axis=1)  # [TILE_E]
    tl.store(Op + offs_e, idx.to(Op.dtype.element_ty), mask=mask_e)


def _npu2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries_shape):
        super().__init__()
        self.boundaries = nn.Parameter(torch.randn(boundaries_shape))

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        boundaries = self.boundaries.contiguous()
        realBL = boundaries.shape[0]
        BL = _npu2(realBL)
        shape = x.shape
        total = x.numel()
        out = torch.empty(shape, dtype=torch.int64, device=x.device)
        TILE_E = 8
        grid = ((triton.cdiv(total, TILE_E)),)
        _bucketize_kernel[grid](x, y, boundaries, out,
                                total, realBL,
                                BL=BL, TILE_E=TILE_E)
        return out
