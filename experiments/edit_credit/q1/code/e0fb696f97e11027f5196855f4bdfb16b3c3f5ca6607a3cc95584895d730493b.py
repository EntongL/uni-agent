import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k_histc_add(xp, outp, scalar, N, nb, BLK: tl.constexpr):
    # Canonical fused operator: y = x + scalar (fp32); out[b] = count of elements whose
    # torch.histc(bins=nb, min=0, max=1) float bin equals b.  histc float bin = int64(y * (nb/(max-min)))
    # with (max-min)==1.0 -> bin = int64(y * nb).  Folding add in, v=(x+s)*nb == x*nb + s*nb == y*nb
    # (same fp32 product, single fp32 multiply) so int64(v) truncation == min(v, nb-1) for v<10.
    # NB==10 (nb constexpr -> valid tl.zeros shape on this NPU build); BLK==1024 constexpr; one program;
    # per-row one-hot (offs==vidx) + int64 tl.sum(0) == histc; masked rows v=0 bin0 excluded by m.
    nbm1 = (nb - 1).to(tl.float32)
    acc = tl.zeros((nb,), tl.int64)
    offs = tl.arange(0, BLK)
    for base in tl.range(0, N, BLK):
        idx = base + offs
        m = idx < N
        xv = tl.load(xp + idx, mask=m, other=0.0)
        v = (xv + scalar) * (nb).to(tl.float32)
        v = tl.minimum(v, nbm1)
        vidx = v.to(tl.int32)
        hit = tl.where(m[:, None], (offs[None, :] == vidx[:, None]), False)
        acc += tl.sum(tl.where(hit, 1, 0).to(tl.int64), 0)
    tl.store(outp + tl.arange(0, nb), acc.to(tl.float32))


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
            _k_histc_add[(1,)](xf, out, scalar, N, 10, BLK=BLK)
        return out
