import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _topk_elu_lastdim_kernel(x_ptr, y_ptr, R, N, NLOG,
                             BLOCK_N: tl.constexpr, BLOCK_R: tl.constexpr):
    r0 = tl.program_id(0) * BLOCK_R
    rr = r0 + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_N)
    mask_r = rr < R
    m2 = mask_r[:, None] & (cols[None, :] < N)
    v = tl.load(x_ptr + rr[:, None] * N + cols[None, :], mask=m2, other=0.0)
    o0 = rr[:, None] * BLOCK_N + cols[None, :]
    tl.store(y_ptr + o0, v)
    for s in tl.range(1, NLOG + 1):
        for k in tl.range(s + 1, 1, -1):
            S = 1 << (k - 1)
            d = 1 << (k - 2)
            if d >= S:
                continue
            DIR = 1 if ((s & k) != 0) else 0
            a_in = (s * 2 + k) & 1
            b_in = a_in ^ 1
            oa = rr[:, None] * BLOCK_N + cols[None, :]
            ob = oa + d * N
            aa = tl.load(y_ptr + a_in * R * BLOCK_N + oa)
            bb = tl.load(y_ptr + b_in * R * BLOCK_N + oa)
            big = tl.maximum(aa, bb)
            small = tl.minimum(aa, bb)
            lo = (cols[None, :] % (2 * S)) < S
            aa_n = tl.where(DIR == 0, tl.where(lo, small, big), tl.where(lo, big, small))
            bb_n = tl.where(DIR == 0, tl.where(lo, big, small), tl.where(lo, small, big))
            tl.store(y_ptr + a_in * R * BLOCK_N + oa, aa_n)
            tl.store(y_ptr + b_in * R * BLOCK_N + ob, bb_n)
    asc = (NLOG & 1) ^ 1
    asc_v = tl.load(y_ptr + asc * R * BLOCK_N + rr[:, None] * BLOCK_N + cols[None, :])
    el = F.elu(asc_v, 1.0)
    tl.store(x_ptr + rr[:, None] * N + cols[None, :], el, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k
        self.elu = nn.ELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.contiguous()
        dev = xf.device
        R = xf.shape[0]
        N = xf.shape[1]
        assert N == self.k, f"only supports k==N last dim (k={self.k}, N={N})"
        NLOG = int(N.bit_length() - 1)
        assert (1 << NLOG) == N
        BN = N
        BR = triton.next_power_of_2(max(1, R))
        buf = torch.empty((2, R, BN), dtype=xf.dtype, device=dev)
        grid = (R // BR,)
        _topk_elu_lastdim_kernel[grid](xf, buf, R, N, NLOG,
                                       BLOCK_N=BN, BLOCK_R=BR)
        return xf


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [128]
