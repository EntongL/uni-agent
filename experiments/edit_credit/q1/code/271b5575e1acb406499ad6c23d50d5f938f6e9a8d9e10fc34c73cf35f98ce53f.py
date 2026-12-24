import torch
import triton
import triton.language as tl


@triton.jit
def _fill_op(X_IN, OUT, n, d, m, IS_INT: tl.constexpr, BLK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLK + tl.arange(0, BLK).to(tl.int64)
    msk = offs < n
    if IS_INT:
        xd = tl.load(X_IN + offs, mask=msk, other=0)
        # floor-div remainder matching torch.remainder for signed integers.
        # Triton signed // truncates toward zero; floor(a/b) = trunc(a/b) - 1
        # exactly when a/b < 0 and a is not an exact multiple of b.
        t0 = xd // d
        neg = (xd < 0) != (d < 0)
        notexact = (t0 * d) != xd
        q = t0 + tl.where(neg & notexact, -1, 0)
        r = xd - q * d
        hit = (r == m)
        ov = tl.where(hit, 0, r)
        tl.store(OUT + offs, ov, mask=msk)
    else:
        xf = tl.load(X_IN + offs, mask=msk, other=0.0)
        r = xf - tl.floor(xf / d) * d
        hit = (r == m)
        ov = tl.where(hit, 0.0, r)
        tl.store(OUT + offs, ov, mask=msk)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divide_by, mask_value):
        super().__init__()
        self.input_size = input_size
        self.divide_by = divide_by
        self.mask_value = mask_value

    def forward(self, x):
        xf = x.reshape(-1)
        nf = xf.numel()
        out = torch.empty_like(x)
        if nf <= 0:
            return out
        opf = out.reshape(-1)
        BLK = 256
        gp = (triton.cdiv(nf, BLK),)
        dt = xf.dtype
        dv = self.divide_by
        mv = self.mask_value
        if isinstance(dv, torch.Tensor):
            dv = dv.item()
        if isinstance(mv, torch.Tensor):
            mv = mv.item()
        is_int = not torch.is_floating_point(dt)
        _fill_op[gp](xf, opf, nf, dv, mv, IS_INT=is_int, BLK=BLK)
        return out
