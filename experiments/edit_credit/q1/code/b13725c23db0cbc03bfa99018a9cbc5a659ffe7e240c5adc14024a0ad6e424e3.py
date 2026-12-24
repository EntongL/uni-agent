import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_rank3(xptr, ooutptr, S0, S1, S2, S3, S4, H, W, C, BC: tl.constexpr):
    cid = tl.program_id(0)
    c = cid // (H * W)
    r = cid - c * (H * W)
    h = r // W
    w = r - h * W
    b = S1
    xoff = c * S1 + h * S2 + w * S3
    cb = tl.arange(0, BC)
    cbm = cb < C
    xb = xoff + (cb - c) * b
    vals = tl.load(xptr + xb, mask=cbm, other=0.0).to(tl.float64)
    vals = tl.where(cbm, vals, 0.0)
    acc = tl.cumsum(vals, 0)
    acc = tl.where(cb == c, acc, 0.0)
    val = tl.sum(acc, 0)
    val32 = val.to(xptr.dtype.element_ty)
    add = (c + h + w).to(tl.int32).to(xptr.dtype.element_ty)
    res = val32 + add
    j = tl.arange(0, BC)
    jm = j < H * W
    tl.store(ooutptr + c * (H * W) + j, res, mask=jm)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        xc = x.contiguous()
        B, C, H, W = list(xc.shape)
        d = self.dim
        if d < 0:
            d = 4 + d
        if d == 0:
            S0, S1, S2, S3, S4 = B, C, H, W, 1
        elif d == 1:
            S0, S1, S2, S3, S4 = 1, B, C, H, W
        elif d == 2:
            S0, S1, S2, S3, S4 = C, 1, B, C, H
        else:
            S0, S1, S2, S3, S4 = H, 1, B, C, H
        out = torch.empty((C, H, W), device=xc.device, dtype=xc.dtype)
        BC = max(1, triton.next_power_of_2(C))
        grid = (C * H * W,)
        _cumsum_rank3[grid](xc, out, S0, S1, S2, S3, S4, H, W, C, BC=BC)
        return out
