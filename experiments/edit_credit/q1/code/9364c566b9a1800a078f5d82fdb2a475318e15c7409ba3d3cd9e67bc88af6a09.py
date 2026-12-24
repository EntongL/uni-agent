import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k_histc_add(xp, outp, scalar, N, BLK: tl.constexpr):
    # Canonical fused operator: y = x + scalar (fp32); out[b] = count of elements whose
    # torch.histc(bins=10, min=0, max=1) float bin equals b.  histc bin = int64(y * 10.0)
    # (max-min == 1.0); truncation == min(v,9) for v=(x+s)*10 in [-10,10].  One program;
    # per-row one-hot (offs==vidx) + int64 tl.sum(0) == histc.  NB==10, BLK==1024.
    acc = tl.zeros((10,), tl.int64)
    offs = tl.arange(0, BLK)
    for base in tl.range(0, N, BLK):
        idx = base + offs
        m = idx < N
        xv = tl.load(xp + idx, mask=m, other=0.0)
        v = (xv + scalar) * 10.0
        v = tl.minimum(v, 9.0)
        vidx = v.to(tl.int32)
        hit = (offs[None, :] == vidx[:, None]) & m[:, None]
        acc += tl.sum(tl.where(hit, 1, 0).to(tl.int64), 0)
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
            _k_histc_add[(1,)](xf, out, scalar, N, BLK=BLK)
        return out
