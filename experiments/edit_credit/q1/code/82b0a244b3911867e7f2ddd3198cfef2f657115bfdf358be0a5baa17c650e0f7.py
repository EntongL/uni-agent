import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k_histc_add(xp, outp, scalar, N, BLK: tl.constexpr):
    # Canonical fused operator: y = x + scalar (fp32); out[b] = count of elements whose
    # torch.histc(bins=10, min=0, max=1) float bin equals b.  histc float bin = int64(y * (nb/(max-min)))
    # with nb==10, (max-min)==1.0 -> bin = int64(y*10.0) == floor(y*10); clamp(bin,0,9) == min(max(v,0),9).
    # Folding add in, v = (x+s)*10.0 == x*10.0 + 10.0*s == y*10 (identical fp32 product, single multiply).
    # bin via int32 truncation of the exact product (== int(y*10) for every y incl. y==10k/10 -> 10k),
    # clamped to [0,9].  Counting: per-row one-hot (offs == vidx) masked by m, summed over rows == histc.
    # Shapes use BLK only (constexpr).  NB==10, BLK==1024.
    acc = tl.zeros((BLK,), tl.int64)
    offs = tl.arange(0, BLK)
    for base in tl.range(0, N, BLK):
        idx = base + offs
        m = idx < N
        xv = tl.load(xp + idx, mask=m, other=0.0)
        v = (xv + scalar) * 10.0
        v = tl.minimum(v, 9.0)
        v = tl.maximum(v, 0.0)
        vidx = v.to(tl.int32)
        hit = tl.where(m[:, None], (offs[None, :] == vidx[:, None]), False)
        acc += tl.sum(tl.where(hit, 1, 0).to(tl.int64), 0)
    tl.store(outp + offs, acc.to(tl.float32))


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
            _k_histc_add[(1,)](xf, out, scalar, N, BLK=BLK)
        return out
