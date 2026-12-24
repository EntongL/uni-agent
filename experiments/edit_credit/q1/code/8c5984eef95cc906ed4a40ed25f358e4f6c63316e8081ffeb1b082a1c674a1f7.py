import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_div_kernel(x_ptr, s_ptr, o_ptr, M, N,
                    BLK_M: tl.constexpr, BLK_N: tl.constexpr, NUM_PROG: tl.constexpr):
    pid0 = tl.program_id(0)
    num_tiles_m = tl.cdiv(M, BLK_M)
    num_tiles_n = tl.cdiv(N, BLK_N)
    per_prog = num_tiles_m * num_tiles_n
    tile0 = pid0 * per_prog
    total_tiles = tl.num_programs(0) * per_prog
    t = tile0
    while t < total_tiles:
        rm = (t % num_tiles_m) * BLK_M + tl.arange(0, BLK_M)
        cn = (t // num_tiles_m) * BLK_N + tl.arange(0, BLK_N)
        mask_m = rm < M
        mask_n = cn < N
        m2 = mask_m[:, None]
        n2 = mask_n[None, :]
        base = x_ptr + rm[:, None] * N + cn[None, :]
        xv = tl.load(base, mask=m2 & n2, other=0.0)
        sv = tl.load(s_ptr + cn, mask=n2, other=1.0)
        xv = xv / sv[None, :]
        tl.store(o_ptr + rm[:, None] * N + cn[None, :], xv, mask=m2 & n2)
        t += NUM_PROG


class ModelNew(nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        std_x = torch.std(x, dim=self.dim, unbiased=self.unbiased)
        o = torch.empty_like(x)
        x = x.contiguous()
        s = std_x.contiguous()
        M, N = x.shape
        BLK_M = 8
        BLK_N = 32
        num_tiles_m = triton.cdiv(M, BLK_M)
        num_tiles_n = triton.cdiv(N, BLK_N)
        per_prog = num_tiles_m * num_tiles_n
        NUM_PROG = 256
        _std_div_kernel[(NUM_PROG,)](x, s, o, M, N,
                                     BLK_M=BLK_M, BLK_N=BLK_N, NUM_PROG=NUM_PROG)
        return o
