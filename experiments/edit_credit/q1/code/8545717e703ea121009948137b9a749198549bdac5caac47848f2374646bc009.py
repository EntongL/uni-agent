import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kern(x_ptr, out_ptr, C, L, n_out, inv_k,
          LB, LN, NB, BM, BC):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    cm = pid_m * C + pid_c
    bL = tl.arange(0, LB)
    bN = tl.arange(0, LN)
    bB = tl.arange(0, NB)
    bM = tl.arange(0, BM)
    bC = tl.arange(0, BC)
    r = tl.exp2(-2.0 * tl.log2(tl.abs(x_ptr[cm * L + bL]) + 1e-5) * 0.5)
    cL = tl.cumsum(r)
    S = tl.sum(r)
    g = S - cL + r
    b1 = bB * 2 + 1
    b2 = bB * 2 + 2
    r1v = tl.load(x_ptr[cm * L + b1])
    r2v = tl.load(x_ptr[cm * L + b2])
    r1 = tl.exp2(-2.0 * tl.log2(tl.abs(r1v) + 1e-5) * 0.5)
    r2 = tl.exp2(-2.0 * tl.log2(tl.abs(r2v) + 1e-5) * 0.5)
    g1 = g[b1]
    g2 = g[b2]
    A1 = tl.sum(g1[None, :] - g2[:, None] + r1[:, None] + r2[:, None], 1)
    A2 = tl.sum(g1[:, None] - g2[None, :] + r1[:, None] + r2[:, None], 1)
    B1 = tl.sum(g2[:, None] - g1[None, :] + r1[:, None] + r2[:, None], 0)
    B2 = tl.sum(g2[None, :] - g1[:, None] + r1[:, None] + r2[:, None], 0)
    v1 = (g1 + r1 + r2 - B1) * inv_k
    v2 = (g2 - A1 - A2) * inv_k
    mrow = pid_m * (C * BC) + bC[:, None]
    mcol = bB[None, :]
    mval = tl.where(bB[None, :] >= 32, v1, v2)
    mval = tl.where(bC[:, None] < C, mval, 0.0)
    tl.store(out_ptr + mrow * n_out + mcol, mval, mask=(bB[None, :] < n_out))


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 1):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, C, L = x.shape
        k, s, p = self.kernel_size, self.stride, self.padding
        n_out = (L + 2 * p - k) // s + 1
        x = x.contiguous()
        out = torch.empty((M, C, n_out), dtype=x.dtype, device=x.device)
        LB = max(triton.next_power_of_2(L), 2)
        LN = max(triton.next_power_of_2(n_out), 2)
        NB = max(triton.next_power_of_2(n_out // 2), 2)
        BC = max(triton.next_power_of_2(C), 1)
        _kern[(M, 1)](x, out, C, L, n_out, 1.0 / float(k),
                      LB, LN, NB, L, BC)
        return out
