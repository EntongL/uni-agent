import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _k_rsqrt_opchain(xp, yp, NE, EPS, BLK: tl.constexpr):
    pid = tl.program_id(0)
    o = pid * BLK + tl.arange(0, BLK)
    m = o < NE
    xv = tl.load(xp + o, mask=m, other=0.0)
    a0 = tl.fma(xv, xv, 0.0)
    b0 = tl.abs(a0)
    a1 = b0 + EPS
    q0 = a1 * a1
    r0 = tl.rsqrt(q0)
    q1 = r0 * r0
    r1 = tl.rsqrt(q1)
    q2 = r1 * r1
    r2 = tl.rsqrt(q2)
    tl.store(yp + o, r2, mask=m)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, L = x.shape
        xf = x.float()
        y = torch.empty((N, C, L), device=x.device, dtype=torch.float32)
        NE = N * C * L
        BLK = 1024
        _k_rsqrt_opchain[(triton.cdiv(NE, BLK),)](xf, y, NE, 1e-5, BLK=BLK)
        out = F.avg_pool1d(y, kernel_size=self.kernel_size, stride=self.stride,
                           padding=self.padding, count_include_pad=False)
        return out.to(x.dtype)
