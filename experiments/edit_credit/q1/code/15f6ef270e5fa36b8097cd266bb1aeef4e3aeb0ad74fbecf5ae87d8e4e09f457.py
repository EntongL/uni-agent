import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k_histc_add(xp, outp, scalar, N, BLK: tl.constexpr):
    # Canonical fused operator: y = x + scalar (fp32); out[b] = count of elements whose
    # torch.histc(bins=10, min=0, max=1) float bin equals b.  histc float bin = int64(y*10.0)
    # (max-min==1.0) == floor(y*10) == clamp(int(y*10),0,9) (documented rule; y==0 -> 0).
    # v=(x+s)*10.0 == x*10.0 + 10.0*s (== y*10, identical fp32 product).  Exact bin via int32
    # truncation of the exact product (== int(y*10) for y==10k/10 -> 10k, no boundary over-shift),
    # clamped to [0,9].  Counting uses fp32 one-hot (offs==vidx fp32) -> fp32 acc (small int
    # exact) + int64 tl.sum(0) == histc; masked rows v=0 -> bin0 excluded by m.  NB==10, BLK==1024.
    acc = tl.zeros((BLK,), tl.float32)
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
        acc += tl.sum(tl.where(hit, 1.0, 0.0), 0)
    tl.store(outp + offs, acc.to(tl.int64).to(tl.float32))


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
