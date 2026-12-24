import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, y_ptr, idx_ptr, N, M, BM: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    row_off = row * N
    mask_m = offs_m < M

    vals = tl.load(x_ptr + row_off + offs_m, mask=mask_m, other=float('inf'))
    vals = tl.erf(vals)

    chosen = tl.zeros([BN], dtype=tl.int32)
    for j in tl.range(0, N):
        joff = j * M + offs_m
        msel = joff < N * M
        sel = (chosen == joff) & msel
        cur = tl.where(sel, float('inf'), vals)
        mrow = tl.min(cur, axis=0)
        cand = (cur == mrow) & msel
        first = tl.min(tl.where(cand, joff, N * M), axis=0)
        chosen = tl.where(offs_n == j, first, chosen)
        tl.store(y_ptr + row * N + j, mrow)
        tl.store(idx_ptr + row * N + j, first // M)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        y = torch.empty_like(x)
        idx = torch.empty((M, N), dtype=torch.int64, device=x.device)
        _erf_sort_kernel[(M,)](x, y, idx, N, M, BM=BM, BN=BN)
        return y, idx
