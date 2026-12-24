import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cchw(xptr, ooutptr, S0, S1, S2, S3, S4, H, W, C, B, BC: tl.constexpr):
    cid = tl.program_id(0)
    b = cid // (C * H * W)
    r = cid - b * (C * H * W)
    c = r // (H * W)
    q = r - c * (H * W)
    h = q // W
    w = q - h * W
    bstr = S1
    xoff = b * S0 + c * S1 + h * S2 + w * S3
    cb = tl.arange(0, BC)
    cbm = cb < C
    xb = xoff + (cb - c) * bstr
    vals = tl.load(xptr + xb, mask=cbm, other=0.0)
    vals = tl.where(cbm, vals, 0.0)
    acc = tl.cumsum(vals, 0)
    acc = tl.where(cb == c, acc, 0.0)
    val = tl.sum(acc, 0)
    add = (c + h + w).to(tl.int32).to(xptr.dtype.element_ty)
    res = val + add
    j = tl.arange(0, BC)
    jm = j < H * W
    tl.store(ooutptr + b * (C * H * W) + c * (H * W) + j, res, mask=jm)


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
        out = torch.empty((C, C, H, W), device=xc.device, dtype=xc.dtype)
        BC = max(1, triton.next_power_of_2(C))
        grid = (B * C * H * W,)
        _cumsum_cchw[grid](xc, out, S0, S1, S2, S3, S4, H, W, C, B, BC=BC)
        return out
