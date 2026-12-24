import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_avgpool1d_kern(Xp, Op, Mp, C, L, n_out, inv125, LB):
    pm = tl.program_id(0)
    pc = tl.program_id(1)
    pj = tl.program_id(2)
    cm = pc * C + pm
    lb = tl.arange(0, LB)
    b1 = (pj * 2 + lb) % L
    b2 = (pj * 2 + 2 + lb) % L
    x1 = tl.load(Xp + cm * L + b1, mask=(pj * 2 + lb) < L, other=0.0)
    x2 = tl.load(Xp + cm * L + b2, mask=(pj * 2 + 2 + lb) < L, other=0.0)
    r1 = tl.math.rsqrt(tl.abs(x1) + 1e-5)
    r2 = tl.math.rsqrt(tl.abs(x2) + 1e-5)
    r1s = tl.sum(r1)
    r2s = tl.sum(r2)
    r1lo = tl.sum(tl.where(lb < LB // 2, r1, 0.0))
    v1 = (r1s + r2s) * inv125
    v2 = (r1s + r2s - r1lo) * inv125
    v = tl.where(lb >= LB // 2, v1, v2)
    vbr = tl.broadcast_to(v, (LB,))
    tl.store(Op + cm * n_out + pj, vbr, mask=(pj * 2 + lb) < L)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 1):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, C, L = x.shape
        s, k, p = self.stride, self.kernel_size, self.padding
        if not (k == 3 and s == 2 and p == 1):
            xt = torch.rsqrt(x.abs() + 1e-5)
            return nn.functional.avg_pool1d(xt, self.kernel_size, self.stride, self.padding)
        n_out = (L + 2 * p - k) // s + 1
        LB = triton.next_power_of_2(L)
        Mp = ((M + 127) // 128) * 128
        MpC = M * C
        xp = x.contiguous().as_strided((MpC + 1, L), (L, 1), 0)
        out = torch.empty((MpC, n_out), dtype=xp.dtype, device=xp.device)
        _rsqrt_avgpool1d_kern[(Mp, C, n_out)](xp, out, Mp, C, L, n_out, 1.0 / float(L - p - s), LB)
        return out.view(M, C, n_out)
