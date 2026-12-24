import torch
import triton
import triton.language as tl


@triton.jit
def _nansum_kernel(xp, yp, outp, SCALAR: tl.constexpr, ROWS: tl.constexpr, D: tl.constexpr, BS: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BS)
    if SCALAR == 0:
        base = tl.load(xp + offs) + tl.load(yp + offs)
        p = tl.full((), float("inf"), tl.float32)
        nn = tl.full((), float("-inf"), tl.float32)
        fin = (base == base) & (base != p) & (base != nn)
        r = tl.sum(tl.where(fin, base, tl.zeros_like(base)), 0)
        tl.store(outp, r)
    else:
        base = tl.load(xp + pid * D + offs) + tl.load(yp + pid * D + offs)
        p = tl.full((), float("inf"), tl.float32)
        nn = tl.full((), float("-inf"), tl.float32)
        fin = (base == base) & (base != p) & (base != nn)
        r = tl.sum(tl.where(fin, base, tl.zeros_like(base)), 0)
        tl.store(outp + pid, r)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = int(scalar)

    def forward(self, x, y):
        xf = x.reshape(-1)
        yf = y.reshape(-1)
        flat = xf.numel()
        rows = yf.numel()
        D = flat // rows
        if self.scalar == 0:
            out = torch.empty(1, device=x.device, dtype=x.dtype)
            grid = 1
        else:
            out = torch.empty(rows, device=x.device, dtype=x.dtype)
            grid = rows
        BS = triton.next_power_of_2(D)
        _nansum_kernel[(grid,)](xf, yf, out, SCALAR=self.scalar, ROWS=rows, D=D, BS=BS)
        if self.scalar == 0:
            return out.reshape(x.shape)
        return out.reshape(y.shape)
