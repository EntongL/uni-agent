import torch
import triton
import triton.language as tl


# Kernel: inclusive prefix over the contiguous leading axis plus the stacked
# spatial-index correction, all as scalar elementwise loads and stores over the
# contiguous flat layout.  No vectorised indexing and no pointer arithmetic.


@triton.jit
def _cma_cumsum_add_grid_kernel(xbase,
                                Cn, Rn, Pn,
                                S, R, P,
                                L, Rpp, Ppp):
    # inclusive prefix over the leading axis (scalar running sum)
    s0 = 0
    r = 0
    rpp0 = 0
    c = 0
    cs = tl.zeros((), tl.float32)
    for cc in tl.static_range(Cn):
        cs = cs + float(tl.load(xbase + cc * S + s0))
        tl.store(xbase + cc * S + s0, cs)
        r = r + Rn * Pn
        s0 = s0 + R
        rpp0 = rpp0 + Rpp
        c = c + 1
    # stacked spatial-index correction over the flat block
    r = 0
    p = 0
    for cc in tl.static_range(Cn):
        r = 0
        for rr in tl.static_range(Rn):
            r = 0
            p = 0
            for pp in tl.static_range(Pn):
                cs = float(tl.load(xbase + cc * S + s0))
                cs = cs + (L + cc + rr + pp)
                tl.store(xbase + cc * S + s0, cs)
                s0 = s0 + R
                p = p + 1
            r = r + Rn * Pn
            s0 = s0 + Ppp
        r = 0
        p = 0
        s0 = 0
        rpp0 = 0


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        d = self.dim if self.dim >= 0 else x.dim() + self.dim
        Cn = int(x.shape[d])
        L = 0
        Rn = 1
        Pn = 1
        R = 1
        P = 1
        Rpp = 1
        Ppp = 1
        S = Cn
        if d == 1:
            Rn = int(x.shape[2])
            Pn = int(x.shape[3])
            S = Rn * Pn
            R = Pn
            P = 1
            Rpp = Pn
            Ppp = 1
        elif d == 2:
            Rn = int(x.shape[1])
            Pn = int(x.shape[2])
            S = Rn * Pn
            R = Pn
            P = 1
            Rpp = Pn
            Ppp = 1
            L = (Rn - 1) * Pn
        else:
            raise RuntimeError("unsupported dim for this task")
        xbase = x
        _cma_cumsum_add_grid_kernel[(1,)](
            xbase, Cn, Rn, Pn, S, R, P, L, Rpp, Ppp)
        return xbase
