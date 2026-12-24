import torch
import triton
import triton.language as tl


@triton.jit
def _diag(X, OUT):
    pid = tl.program_id(0)
    offs = tl.arange(0, 4)
    x = tl.load(X + offs)

    # F1 fp64 load+op
    xd = tl.cast(x, tl.float64)
    xd = xd * 1.5

    # F2 fp32 sin
    xs = tl.sin(x)

    # F3 fp32 scalar broadcast into vector
    sc = tl.where(offs == 0, 3.0, 0.0)
    xs = xs + sc

    # F4 int scalar broadcast (the earlier crash candidate)
    k0 = tl.where(offs == 0, 2, 0)
    k1 = tl.where(offs == 0, 3, 0)
    idx = tl.where(k0 == 0, 0, -k1)
    o = tl.where(idx == 0, 1.0, 0.0)

    # F5 fp32 join reduce
    j = tl.join(x, o)
    r = tl.max(j, 0)

    # F6 fp32 sum reduce
    s = tl.sum(x, 0)

    # F7 int join reduce
    ji = tl.join(x, tl.cast(o, tl.int32))
    ri = tl.max(ji, 0)

    # F8 reshape [4]->[2,2]
    rr = tl.reshape(x, (2, 2))
    # F9 sum over axis1 of [2,2] -> [2]
    rs = tl.sum(rr, 1)

    # F10 scalar store
    tl.store(OUT + offs, xs)
    tl.store(OUT + 4 + offs, o)
    tl.store(OUT + 8 + offs, tl.cast(xd, tl.float32))
    tl.store(OUT + 12 + offs, tl.cast(r, tl.float32))
    tl.store(OUT + 16 + offs, tl.cast(s, tl.float32))
    tl.store(OUT + 20 + offs, tl.cast(ri, tl.float32))
    tl.store(OUT + 24 + offs, tl.cast(rs, tl.float32))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty((28,), dtype=torch.float32, device=x.device)
        _diag[(1,)](x, out)
        return out
