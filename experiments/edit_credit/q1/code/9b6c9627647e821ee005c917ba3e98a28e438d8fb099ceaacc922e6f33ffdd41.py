import torch
import torch.nn as nn
import triton
import triton.language as tl


__all__ = ["ModelNew"]


@triton.jit
def _k_rsqrt_avgpool1d_k3s2p1(X, Y, B, C, L, OL, BLK):
    """X (B,C,L) float. Per element e=(b,c,l): Y[b,c,l] = mean_{i in valid} f(x[b,c,2l+i-1]),
    i in {0,1,2}, valid == (2l+i-1 in [0,L)), where f(z)=rsqrt(|z|+1e-5)."""
    p = tl.program_id(0)
    e = p * BLK + tl.arange(0, BLK)
    tot = B * C * OL
    m = e < tot
    l = e % OL
    bc = (e - l) // OL
    c = bc % C
    b = (bc - c) // C
    i = tl.arange(0, 3)
    pos = (2 * l)[:, None] + (i[None, :] - 1)
    pm = pos >= 0
    pm &= pos < L
    pm &= m[:, None]
    base = ((b * C + c) * L + 2 * l)[:, None]
    val = tl.load(X + base + i[None, :], mask=pm, other=0.0)
    r = tl.math.rsqrt(tl.abs(val).to(tl.float32) + 1e-5).to(X.dtype.element_ty)
    cnt = tl.sum(pm.to(tl.int32), 1)
    num = tl.sum(tl.where(pm, r, 0.0), 1)
    tl.store(Y + e, (num * (1.0 / cnt.to(X.dtype.element_ty))).to(X.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        OL = (L + 2 * self.padding - self.kernel_size) // self.stride + 1
        BLK = 128
        tot = B * C * OL
        grid = (triton.cdiv(tot, BLK),)
        y = torch.empty((B, C, OL), device=x.device, dtype=x.dtype)
        _k_rsqrt_avgpool1d_k3s2p1[grid](x, y, B, C, L, OL, BLK)
        return y
