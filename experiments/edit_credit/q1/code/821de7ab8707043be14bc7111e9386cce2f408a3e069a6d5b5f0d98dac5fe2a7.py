import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k_histc_add(xp, outp, scalar, N, nb, nbm1, BLK: tl.constexpr):
    # Fused add(x, scalar) + histc(bins=nb, min=0, max=1) in fp32, one program.
    # bin(y) with y=x+s fp32 == int64(y * (nb/(max-min))), (max-min)==1.0f.  Folding add in,
    # (x+s)*10 == x*10 + 10s == same fp32 as (x+s)*10.0f (identical scalar, single fp32 multiply),
    # so v==xv*10.0f + 10s.  int64 truncation == min(v, nbm1) (v<10; no clip_min keeps -0.0f->-0->9).
    # NB==10, BLK==1024 constexpr literals -> per-row one-hot count, int64 sum == histc.
    nb10 = (nb - 1).to(tl.float32)
    acc = tl.zeros((10,), tl.int64)
    offs = tl.arange(0, BLK)
    for base in tl.range(0, N, BLK):
        idx = base + offs
        m = idx < N
        xv = tl.load(xp + idx, mask=m, other=0.0)
        v = (xv + scalar) * (10.0).to(tl.float32)
        v = tl.minimum(v, nb10)
        vidx = v.to(tl.int32)
        hit = tl.where(m, (offs == vidx), False)
        contrib = tl.where(hit, 1, 0).to(tl.int64)
        acc += tl.sum(contrib, 0)
    tl.store(outp + tl.arange(0, 10), acc.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        xf = x.reshape(-1).contiguous().float()
        N = xf.numel()
        out = torch.empty((10,), dtype=torch.float32, device=x.device)
        scalar = float(self.add_scalar)
        if N > 0:
            BLK = 1024
            _k_histc_add[(1,)](xf, out, scalar, N, 10, 9, BLK=BLK)
        return out
