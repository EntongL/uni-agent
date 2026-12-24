import torch
import triton
import triton.language as tl


@triton.jit
def _nansum_scalar_kernel(xp, yp, dim, outp, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    base = tl.load(xp + offs) + tl.load(yp + offs)
    p = tl.full((), float("inf"), tl.float32)
    nn = tl.full((), float("-inf"), tl.float32)
    fin = (base == base) & (base != p) & (base != nn)
    r = tl.sum(tl.where(fin, base, tl.zeros_like(base)), 0)
    tl.store(outp, r)


@triton.jit
def _nansum_rows_kernel(xp, yp, dim, outp, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = tl.load(xp + pid * dim + offs) + tl.load(yp + pid * dim + offs)
    p = tl.full((), float("inf"), tl.float32)
    nn = tl.full((), float("-inf"), tl.float32)
    fin = (base == base) & (base != p) & (base != nn)
    r = tl.sum(tl.where(fin, base, tl.zeros_like(base)), 0)
    tl.store(outp + pid, r)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x, y):
        x = x.reshape(-1)
        y = y.reshape(-1)
        if self.scalar == 0:
            dim = x.numel()
            out = torch.empty(1, device=x.device, dtype=x.dtype)
            BS = triton.next_power_of_2(max(dim, 1))
            _nansum_scalar_kernel[(1,)](x, y, dim, out, BLOCK_SIZE=BS)
            return out.reshape(())
        rows = y.numel()
        dim = x.numel() // rows
        out = torch.empty(rows, device=x.device, dtype=x.dtype)
        BS = triton.next_power_of_2(max(dim, 1))
        _nansum_rows_kernel[(rows,)](x, y, dim, out, BLOCK_SIZE=BS)
        return out.reshape(x.shape)
