import torch
import triton
import triton.language as tl


# Ascending bitonic sort of one row of length N (compile-time power of two) using
# an explicit compare-exchange network. Triton register tensors cannot be gathered
# by a data-dependent lane index, so each compare-exchange reads/writes its two
# operands through a per-row global scratch buffer with tl.load / tl.store at
# computed offsets. One program sorts one row.
@triton.jit
def _bitonic_row_kernel(x_ptr, o_ptr, scr_ptr, row_stride, N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, N)

    sbase = scr_ptr + row * N
    xbase = x_ptr + row * row_stride

    # Initialise scratch with the row values.
    vals = tl.load(xbase + offs)
    tl.store(sbase + offs, vals)

    # Bitonic sorting network, ascending final order.
    # k: current bitonic sequence length; j: comparison step.
    for k in tl.static_range(1, tl.ceil_log2(N) + 1):
        ksize = 1 << k  # == 2,4,...,N
        for jexp in tl.static_range(k - 1, -1, -1):
            j = 1 << jexp  # k/2, k/4, ..., 1
            twoj = j << 1
            # partner offset for this lane
            poff = offs ^ j
            # own this unordered pair exactly once: lane in clear-k set and lower index
            inseq = (offs & ksize) == 0
            owner = inseq & (offs < poff)
            # direction: ascending when (i & 2j) == 0 else descending
            asc = (offs & twoj) == 0

            va = tl.load(sbase + offs)
            vb = tl.load(sbase + poff)

            # ordered pair according to direction
            lo = tl.minimum(va, vb)
            hi = tl.maximum(va, vb)
            # ascending -> self gets lo, partner gets hi ; descending -> self gets hi
            self_new = tl.where(asc, lo, hi)
            par_new = tl.where(asc, hi, lo)

            # write only owning lanes; use masked stores. Both positions of an
            # owned pair are written by that single owner lane.
            tl.store(sbase + offs, self_new, mask=owner)
            tl.store(sbase + poff, par_new, mask=owner)

    # read sorted result back out
    out = tl.load(sbase + offs)
    tl.store(o_ptr + row * row_stride + offs, out)


@triton.jit
def _bitonic_row_kernel_pow2(x_ptr, o_ptr, scr_ptr, n_rows, C: tl.constexpr, N: tl.constexpr):
    # C == N (power of two, no padding). row_stride == N.
    _bitonic_row_kernel(x_ptr, o_ptr, scr_ptr, N, N)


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

        # Move sorted axis to last; collapse leading dims into rows.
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

        # next power of two >= Cc for the register/scratch width
        N = 1
        while N < Cc:
            N <<= 1
        padded = (N != Cc)

        if padded:
            negf = torch.finfo(wt.dtype).min if not torch.is_floating_point(wt) else float('-inf')
            # pad with -inf so trimmed sorted prefix equals true sorted values
            srcp = torch.full((rows, N), negf, device=xc.device, dtype=wt.dtype)
            srcp[:, :Cc] = wt2
            srcflat = srcp
            ostride = N
        else:
            srcflat = wt2
            ostride = Cc

        scr = torch.empty((rows, N), device=xc.device, dtype=wt.dtype)
        dst = torch.empty((rows, N), device=xc.device, dtype=wt.dtype)

        _bitonic_row_kernel[(rows,)](srcflat, dst, scr, ostride, N=N)

        res2 = dst[:, :Cc]
        res = res2.view(lead + [Cc])
        if perm != list(range(nd)):
            inv = [0] * nd
            for i, p in enumerate(perm):
                inv[p] = i
            res = res.permute(inv).contiguous()
        return res.view(shape)
