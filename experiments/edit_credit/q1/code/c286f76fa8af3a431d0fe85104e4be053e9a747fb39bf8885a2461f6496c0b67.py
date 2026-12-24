import torch
import triton
import triton.language as tl


@triton.jit
def _stack_ceil_pair(X_ptr, Y_ptr, OUT_ptr, HALF,
                     BLOCK_INNER: tl.constexpr):
    """dim==0 fast path. flat out: [0:HALF]==x, [HALF:TOTAL]==y."""
    base = tl.program_id(0).to(tl.int64) * BLOCK_INNER
    offs = base + tl.arange(0, BLOCK_INNER)
    mask = offs < HALF

    xv = tl.load(X_ptr + offs, mask=mask, other=0.0)
    tl.store(OUT_ptr + offs, tl.ceil(xv), mask=mask)

    yv = tl.load(Y_ptr + offs, mask=mask, other=0.0)
    tl.store(OUT_ptr + HALF + offs, tl.ceil(yv), mask=mask)


@triton.jit
def _stack_ceil_general(X_ptr, Y_ptr, OUTb_ptr, HALF, META,
                        ND: tl.constexpr, BLOCK_INNER: tl.constexpr):
    """General inserted-axis path (axis d, d>0).
    META (int64), ND==nd actual rank of x:
      [0:ND]        x shapes  XSH[k]
      [ND:2ND]      x strides XST[k]  (informational, unused in math)
      [2ND]         strO_d    (row-major stride of inserted size-2 axis in out)
      [2ND+1]       d
      [4ND+2 : 4ND+2+ND]  WXP[k] = out stride contributed by x-axis k
    For each x flat j: decompose to m[k]; of0=sum m[k]*WXP[k]; of1=of0+strO_d.
      OUTb[of0]=ceil(x[j]); OUTb[of1]=ceil(y[j]).
    """
    strOd = tl.load(META + (2 * ND))
    WXP = META + (4 * ND + 2)

    j0 = tl.program_id(0).to(tl.int64) * BLOCK_INNER
    jb = j0 + tl.arange(0, BLOCK_INNER)
    jmask = jb < HALF

    r = tl.where(jmask, jb, 0)
    acc = tl.zeros((BLOCK_INNER,), dtype=tl.int64)
    for k in tl.range(0, ND):
        a = ND - 1 - k
        XSHa = tl.load(META + a)
        WKa = tl.load(WXP + a)
        mk = r % XSHa
        r = r // XSHa
        acc += mk * WKa
    of0 = acc
    of1 = acc + strOd

    xv = tl.load(X_ptr + jb, mask=jmask, other=0.0)
    yv = tl.load(Y_ptr + jb, mask=jmask, other=0.0)
    tl.store(OUTb_ptr + of0, tl.ceil(xv), mask=jmask)
    tl.store(OUTb_ptr + of1, tl.ceil(yv), mask=jmask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        HALF = x.numel()
        nd = x.dim()
        d = int(self.dim)

        out_shape = list(x.shape)
        out_shape.insert(d, 2)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        BLOCK_INNER = 4096

        if d == 0:
            out_flat = out.reshape(-1)
            xa = x.reshape(-1)
            ya = y.reshape(-1)
            grid = (triton.cdiv(HALF, BLOCK_INNER),)
            _stack_ceil_pair[grid](xa, ya, out_flat, HALF,
                                   BLOCK_INNER=BLOCK_INNER)
            return out

        xs = list(x.shape)
        xst = [1] * nd
        run = 1
        for i in range(nd - 1, -1, -1):
            xst[i] = run
            run *= xs[i]
        os_ = list(out_shape)
        ostr = [1] * (nd + 1)
        runo = 1
        for i in range(nd, -1, -1):
            ostr[i] = runo
            runo *= os_[i]
        strOd = ostr[d]
        wX = [ostr[k if k < d else k + 1] for k in range(nd)]

        size = 4 * nd + 2 + nd
        meta = [0] * size
        for k in range(nd):
            meta[k] = int(xs[k])
        for k in range(nd):
            meta[nd + k] = int(xst[k])
        meta[2 * nd] = int(strOd)
        meta[2 * nd + 1] = int(d)
        wbase = 4 * nd + 2
        for k in range(nd):
            meta[wbase + k] = int(wX[k])
        meta_t = torch.tensor(meta, dtype=torch.int64, device=x.device)

        outb = out.reshape(-1)
        xa = x.reshape(-1)
        ya = y.reshape(-1)
        grid = (triton.cdiv(HALF, BLOCK_INNER),)
        _stack_ceil_general[grid](xa, ya, outb, HALF, meta_t,
                                  ND=nd, BLOCK_INNER=BLOCK_INNER)
        return out
