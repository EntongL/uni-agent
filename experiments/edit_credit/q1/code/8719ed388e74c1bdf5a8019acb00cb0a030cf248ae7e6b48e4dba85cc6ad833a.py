import torch
import triton
import triton.language as tl


# Ascending sort of each contiguous row of length N (compile-time power of two)
# using tl.sort on a register vector. One program per row.
@triton.jit
def _sort_rows_kernel(x_ptr, o_ptr, row_stride, N: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, N)
    base = pid * row_stride
    vals = tl.load(x_ptr + base + offs)
    vals = tl.sort(vals, dim=0)
    tl.store(o_ptr + base + offs, vals)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, weight_shape):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(*weight_shape))
        self.dim = dim

    def forward(self, x):
        # argsort(x, dim) then gather == sort the values of x ascending along dim.
        # Reference: 2D (rows, C), dim=1 -> each contiguous row of length C.
        x2 = x.contiguous()
        shape = x2.shape
        C = shape[self.dim]
        # Move sorted axis to last, collapse the rest into rows. Reference dim=1
        # on a 2D tensor keeps rows already contiguous; general path uses permute.
        nd = x2.dim()
        perm = [d for d in range(nd) if d != self.dim] + [self.dim]
        if perm != list(range(nd)):
            xw = x2.permute(perm).contiguous()
        else:
            xw = x2
        lead_shape = xw.shape[:-1]
        rows = 1
        for s in lead_shape:
            rows *= s
        Cc = xw.shape[-1]
        rows_i = rows

        # pad C up to next power of two for tl.arange/tl.sort register size.
        N = 1
        while N < Cc:
            N <<= 1
        padded = (N != Cc)
        if padded:
            xp = torch.full((rows_i, N), float('inf'), device=x2.device, dtype=x2.dtype)
            xp[:, :Cc] = xw.reshape(rows_i, Cc)
            src2d = xp
            ostride = N
        else:
            src2d = xw.view(rows_i, Cc)
            ostride = Cc

        # choose a flat destination of (rows, N) then trim.
        dst = torch.empty((rows_i, N), device=x2.device, dtype=x2.dtype)
        _sort_rows_kernel[(rows_i,)](src2d, dst, ostride, N=N)

        if padded:
            res2d = dst[:, :Cc]
        else:
            res2d = dst
        # reshape back to leading shape + C, then inverse-permute to original.
        res = res2d.reshape(lead_shape + (Cc,))
        if perm != list(range(nd)):
            inv = [0] * nd
            for i, p in enumerate(perm):
                inv[p] = i
            res = res.permute(inv).contiguous()
        return res.view(shape)
