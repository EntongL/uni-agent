import torch
import triton
import triton.language as tl

BS: tl.constexpr = 256
GRID: tl.constexpr = 256


@triton.jit
def _add_nansum(x_ptr, y_ptr, out_ptr, numel, nblk, mode):
    # mode 0 -> write per-element (x+y) to out (shape x.shape)
    # mode 1 -> each program computes a full nan-sum scalar into out[pid]
    pid = tl.program_id(0)
    off = pid * BS + tl.arange(0, BS)
    m = off < numel
    if mode == 0:
        v = tl.load(x_ptr + off, mask=m, other=0.0) + tl.load(y_ptr + off, mask=m, other=0.0)
        tl.store(out_ptr + off, v, mask=m)
    else:
        # loop tiles with tl.arange across whole flat vector, fixed grid of GRID
        # each program strides by tl.num_programs(0) over the flat vector
        step = tl.num_programs(0)
        acc = 0.0
        cnt = 0.0
        base = pid * BS
        for i in tl.range(0, nblk):
            o = base + i * BS + tl.arange(0, BS)
            mm = o < numel
            vv = tl.load(x_ptr + o, mask=mm, other=0.0) + tl.load(y_ptr + o, mask=mm, other=0.0)
            isf = (vv == vv) & mm
            acc += tl.sum(tl.where(isf, vv, 0.0), 0)
            cnt += tl.sum(tl.where(isf, 1.0, 0.0), 0)
        tl.store(out_ptr + pid, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x, y):
        nd = x.dim()
        numel = x.numel()
        dt = x.dtype
        dev = x.device
        k = self.scalar
        kk = nd if k is None else (k + nd if k < 0 else k)
        a = x.reshape(numel).contiguous()
        b = y.reshape(numel).contiguous()
        if numel == 0:
            return torch.empty(x.shape[:kk] + (1,), dtype=dt, device=dev)
        if kk == 0:
            out = torch.empty_like(a)
            _add_nansum[(GRID,)](a, b, out, numel, triton.cdiv(numel, BS), 0)
            return out.reshape(x.shape)
        o = torch.empty(1, dtype=dt, device=dev)
        _add_nansum[(1,)](a, b, o, numel, triton.cdiv(numel, BS), 1)
        if kk == nd:
            return o.reshape(())
        return o.reshape(x.shape[:kk] + (1,))
