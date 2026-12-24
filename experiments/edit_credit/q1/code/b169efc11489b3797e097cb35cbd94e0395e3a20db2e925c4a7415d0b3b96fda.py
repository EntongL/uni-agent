import torch
import triton
import triton.language as tl


@triton.jit
def _nansum_flat_kernel(xp, yp, op, D, BS: tl.constexpr):
    # One program: elementwise add of the length-D vectors x and y, then a
    # nan-aware sum. Finite detection uses only scalar == / != (nan is the
    # unique value that fails equality with itself and with +/-inf).
    offs = tl.arange(0, BS)
    m = offs < D
    x = tl.load(xp + offs, mask=m, other=0.0)
    y = tl.load(yp + offs, mask=m, other=0.0)
    base = x + y
    p = tl.full((), float("inf"), tl.float32)
    nn = tl.full((), float("-inf"), tl.float32)
    fin = (base == base) & (base != p) & (base != nn)
    s = tl.sum(tl.where(fin, base, tl.zeros_like(base)), 0)
    tl.store(op, s)


@triton.jit
def _nansum_2d_kernel(xp, yp, op, R, D, BS: tl.constexpr):
    # One program: add one x row to all R y rows, then nan-sum each result
    # row over D -> R outputs. x is read broadcast from a flat [D] vector.
    offs = tl.arange(0, BS)
    m = offs < D
    x = tl.load(xp + offs, mask=m, other=0.0)
    p = tl.full((), float("inf"), tl.float32)
    nn = tl.full((), float("-inf"), tl.float32)
    for r in tl.range(R):
        y = tl.load(yp + r * D + offs, mask=m, other=0.0)
        base = x + y
        fin = (base == base) & (base != p) & (base != nn)
        s = tl.sum(tl.where(fin, base, tl.zeros_like(base)), 0)
        tl.store(op + r, s)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = int(scalar)

    def forward(self, x, y):
        if self.scalar == 0:
            # torch.add(x, y) broadcasts x over y; y is the 1-D shape [D].
            # x = [1, D] (or [D]); x.reshape(-1) is row-major length D == y.
            D = y.numel()
            xf = x.reshape(-1).contiguous()
            yf = y.reshape(-1).contiguous()
            if xf.shape[0] == 1:
                xf = xf.expand(D).contiguous()
            out = torch.empty((1,), device=x.device, dtype=x.dtype)
            BS = triton.next_power_of_2(D)
            _nansum_flat_kernel[(1,)](xf, yf, out, D, BS)
            # torch.nansum(x, 0) drops dim 0 -> shape (D,).
            return out.reshape(y.shape)
        # scalar == 1: torch.add(x, y) broadcasts x over y = [R, D]; nansum
        # over dim 1 -> shape (R,). x must be broadcastable to [R, D] (x=[D]
        # -> x.reshape(-1)=[D] read broadcast, or x=[R,D] row-major flat [R*D]).
        R = y.shape[0]
        D = y.numel() // R
        yf = y.reshape(-1).contiguous()
        xflat = x.reshape(-1).contiguous()
        out = torch.empty((R,), device=x.device, dtype=x.dtype)
        if xflat.numel() == R * D:
            xf = xflat
        else:
            xf = xflat.expand(R * D).contiguous()
        BS = triton.next_power_of_2(D)
        _nansum_2d_kernel[(1,)](xf, yf, out, R, D, BS)
        return out.reshape(y.shape)
