import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_c321_kernel(xptr, ooutptr, S0, S1, S2, S3, S4, T1, T2, T3, T4,
                        C, H, W, BC: tl.constexpr):
    pid = tl.program_id(0)
    ci = pid
    b = ci // (C * H * W)
    r = ci - b * (C * H * W)
    c = r // (H * W)
    s = r - c * (H * W)
    h = s // W
    w = s - h * W

    xoff = b * S0 + c * S1 + h * S2 + w * S3
    acc = tl.zeros((BC,), dtype=xptr.dtype.element_ty)
    cb = tl.arange(0, BC)
    cbm = cb < C
    xb = xoff - c * S1 + cb[:, None] * S1
    vals = tl.load(xptr + xb, mask=cbm[:, None], other=0.0)
    vals = tl.where(cbm[:, None], vals, 0.0)
    acc = tl.cumsum(vals, 0)
    val = tl.sum(tl.where(cb == c, acc, 0.0), 0)

    j1 = c
    j2 = h
    j3 = w
    base = b * T1 + j1 * T2 + j2 * T3 + j3
    j4 = tl.arange(0, BC)
    j4m = j4 < C
    offs = base + j4
    out = tl.zeros((BC,), dtype=xptr.dtype.element_ty)
    out = tl.where(j4m, out, 0.0)
    add = (j1 + j2 + j3).to(xptr.dtype)
    tl.store(ooutptr + offs, val.to(xptr.dtype) + add, mask=j4m)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = list(x.shape)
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
        T1 = C
        T2 = C * H
        T3 = C * H * W
        T4 = C * H * W
        out = torch.empty((C, C, H, W), device=x.device, dtype=x.dtype)
        BC = max(1, triton.next_power_of_2(C))
        grid = (B * C * H * W,)
        _cumsum_c321_kernel[grid](x, out, S0, S1, S2, S3, S4, T1, T2, T3, T4,
                                  C, H, W, BC=BC)
        return out
