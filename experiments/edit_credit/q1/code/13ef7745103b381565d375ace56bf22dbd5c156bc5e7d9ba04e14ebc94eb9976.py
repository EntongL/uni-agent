import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(
    x_ptr, out_ptr, R, C,
    RB: tl.constexpr, CB: tl.constexpr,
):
    # out[k,i] = sum_{j<=k} x[i,j].  2D grid (i-block, k-block).
    # Carry-free: each program holds a running scalar per row; intra-block via
    # tl.cumsum over the contiguous inner (k) axis.
    i0 = tl.program_id(0)
    k0 = tl.program_id(1)
    oi = i0 * RB + tl.arange(0, RB)
    ok = k0 * CB + tl.arange(0, CB)
    im = oi < R
    km = ok < C
    m2 = im[:, None] & km[None, :]

    x_tile = tl.load(x_ptr + oi[:, None] * C + ok[None, :], mask=m2, other=0.0)
    running = tl.zeros((RB,), dtype=x_ptr.dtype.element_ty)
    acc = tl.cumsum(x_tile, axis=1) + running[:, None]
    tl.store(out_ptr + ok[:, None] * R + oi[None, :], tl.trans(acc), mask=km[:, None] & im[None, :])
    running += tl.sum(x_tile, axis=1)

    for i in range(k0):
        okc = i * CB + tl.arange(0, CB)
        kc = okc < C
        mc = im[:, None] & kc[None, :]
        xt = tl.load(x_ptr + oi[:, None] * C + okc[None, :], mask=mc, other=0.0)
        running += tl.sum(xt, axis=1)


def _p2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        R = x.shape[self.dim1]
        C = x.shape[self.dim2]
        out = torch.empty((R, C), device=x.device, dtype=x.dtype)
        RB = min(_p2(R), 16)
        CB = min(_p2(C), 16)
        _transpose_cumsum_kernel[(triton.cdiv(R, RB), triton.cdiv(C, CB))](
            x, out, R, C, RB, CB, num_stages=1,
        )
        return out
