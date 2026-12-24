import torch
import triton
import triton.language as tl


@triton.jit
def _fill_f32(XP, OP, n, df, mf, BLK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLK + tl.arange(0, BLK).to(tl.int64)
    mask = offs < n
    xf = tl.load(XP + offs, mask=mask, other=0.0)
    r = xf - tl.floor(xf / df) * df
    hit = (r == mf)
    ov = tl.where(hit, 0.0, r)
    tl.store(OP + offs, ov, mask=mask)


@triton.jit
def _fill_f64(XP, OP, n, df, mf, BLK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLK + tl.arange(0, BLK).to(tl.int64)
    mask = offs < n
    xf = tl.load(XP + offs, mask=mask, other=0.0).to(tl.float64)
    dfp = tl.cast(df, tl.float64)
    mfp = tl.cast(mf, tl.float64)
    r = xf - tl.floor(xf / dfp) * dfp
    hit = (r == mfp)
    ov = tl.where(hit, tl.cast(0, tl.float64), r)
    tl.store(OP + offs, ov, mask=mask)


@triton.jit
def _fill_i(XP, OP, n, d0, m0, DT, BLK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLK + tl.arange(0, BLK).to(tl.int64)
    mask = offs < n
    xt = tl.load(XP + offs, mask=mask, other=tl.cast(0, DT)).to(DT)
    dn = tl.cast(d0, DT)
    mn = tl.cast(m0, DT)
    # floor-div remainder matching torch.remainder for signed integers.
    # Triton signed // truncates toward zero; floor(a/b) = trunc(a/b) - 1
    # exactly when a/b < 0 and a is not an exact multiple of b.
    t0 = xt // dn
    neg = (xt < 0) != (dn < 0)
    notexact = (t0 * dn) != xt
    q = t0 + tl.where(neg & notexact, -1, 0)
    r = xt - q * dn
    hit = (r == mn)
    ov = tl.where(hit, tl.cast(0, DT), r)
    tl.store(OP + offs, ov, mask=mask)


def _as_py_scalar(v):
    if isinstance(v, torch.Tensor):
        v = v.item()
    return v


def _build_int_map():
    m = {}
    pairs = [
        ("int8", torch.int8), ("int16", torch.int16),
        ("int32", torch.int32), ("int64", torch.int64),
        ("uint8", torch.uint8), ("uint16", torch.uint16),
        ("uint32", torch.uint32), ("uint64", torch.uint64),
    ]
    for tlname, pt in pairs:
        tt = getattr(tl, tlname, None)
        if tt is not None:
            try:
                m[pt] = tt
            except Exception:
                pass
    return m


_INT_MAP = _build_int_map()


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
        dv = _as_py_scalar(self.divide_by)
        mv = _as_py_scalar(self.mask_value)
        dt = xf.dtype
        if dt == torch.float32:
            _fill_f32[gp](xf, opf, nf, float(dv), float(mv), BLK=BLK)
        elif dt == torch.float64:
            _fill_f64[gp](xf, opf, nf, dv, mv, BLK=BLK)
        else:
            tl_dt = _INT_MAP.get(dt)
            if tl_dt is None:
                # Fallback for unusual integer dtypes: compute in int64 then cast back.
                tmp64 = torch.empty_like(out, dtype=torch.int64)
                op64 = tmp64.reshape(-1)
                dvI = int(float(dv))
                mvI = int(float(mv))
                # emulate by promoting through a widened load via a temp contiguous int64 copy
                x64 = xf.to(torch.int64)
                _fill_i[gp](x64, op64, nf, dvI, mvI, tl.int64, BLK=BLK)
                out.view(-1).copy_(tmp64.view(-1).to(dt))
            else:
                dvI = int(float(dv))
                mvI = int(float(mv))
                _fill_i[gp](xf, opf, nf, dvI, mvI, tl_dt, BLK=BLK)
        return out
