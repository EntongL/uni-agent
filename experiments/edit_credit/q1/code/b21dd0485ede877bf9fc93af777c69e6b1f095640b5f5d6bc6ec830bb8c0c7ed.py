import torch
import triton
import triton.language as tl


# Ascending bitonic sort of one row of length N (compile-time power of two) using
# an explicit compare-exchange sorting network. Triton register tensors cannot be
# gathered by a data-dependent lane index, so each compare-exchange reads/writes its
# two operands through a per-row global scratch buffer with tl.load / tl.store at
# computed offsets. One program sorts one row. LOGN = log2(N) passed from host.
@triton.jit
def _bitonic_row_kernel(x_ptr, o_ptr, scr_ptr, row_stride, N: tl.constexpr, LOGN: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, N)

    sbase = scr_ptr + row * N
    xbase = x_ptr + row * row_stride

    # Initialise scratch with the row values.
    vals = tl.load(xbase + offs)
    tl.store(sbase + offs, vals)

    # Bitonic sorting network, ascending final order.
    # ke = 1..LOGN  -> ksize = 2^ke in {2,4,...,N}
    # je = ke-1 .. 0 -> step = 2^je in {ksize/2, ksize/4, ..., 1}
    for ke in tl.static_range(1, LOGN + 1):
        ksize = 1 << ke
        for je in tl.static_range(ke - 1, -1, -1):
            j = 1 << je
            twoj = j << 1
            poff = offs ^ j
            # this lane sits in a ksize-block whose high bit is clear
            inseq = (offs & ksize) == 0
            # execute each unordered wire-pair {offs, offs^j} exactly once
            owner = inseq & (offs < poff)
            # direction is independent of which member is called "i"
            asc = (offs & twoj) == 0

            va = tl.load(sbase + offs)
            vb = tl.load(sbase + poff)

            lo = tl.minimum(va, vb)
            hi = tl.maximum(va, vb)
            self_new = tl.where(asc, lo, hi)
            par_new = tl.where(asc, hi, lo)

            tl.store(sbase + offs, self_new, mask=owner)
            tl.store(sbase + poff, par_new, mask=owner)

    out = tl.load(sbase + offs)
    tl.store(o_ptr + row * row_stride + offs, out)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, weight_shape):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(*weight_shape))
        self.dim = dim

    def forward(self, x):
        xc = x.contiguous()
        shape = list(xc.shape)
        nd = xc.dim()
        d = self.dim
        C = shape[d]

        perm = [q for q in range(nd) if q != d] + [d]
        if perm != list(range(nd)):
            wt = xc.permute(perm).contiguous()
        else:
            wt = xc
        lead = list(wt.shape[:-1])
        Cc = wt.shape[-1]
        rows = 1
        for s in lead:
            rows *= s
        wt2 = wt.view(rows, Cc)

        N = 1
        while N < Cc:
            N <<= 1
        LOGN = 0
        while (1 << LOGN) < N:
            LOGN += 1
        padded = (N != Cc)

        if padded:
            srcp = torch.full((rows, N), float('-inf'), device=xc.device, dtype=wt.dtype)
            srcp[:, :Cc] = wt2
            srcflat = srcp
            ostride = N
        else:
            srcflat = wt2
            ostride = Cc

        scr = torch.empty((rows, N), device=xc.device, dtype=wt.dtype)
        dst = torch.empty((rows, N), device=xc.device, dtype=wt.dtype)

        _bitonic_row_kernel[(rows,)](srcflat, dst, scr, ostride, N=N, LOGN=LOGN)

        res2 = dst[:, :Cc]
        res = res2.view(lead + [Cc])
        if perm != list(range(nd)):
            inv = [0] * nd
            for i, p in enumerate(perm):
                inv[p] = i
            res = res.permute(inv).contiguous()
        return res.view(shape)
