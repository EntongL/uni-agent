import torch
import triton
import triton.language as tl


@triton.jit
def _erf_bitonic_sort_row(x_ptr, out_ptr, idx_ptr,
                          M, N,
                          BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = row * N

    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    v = tl.erf(x)
    k = offs.to(tl.int32)

    # even/odd compare-exchange pairing (stable ascending)
    ev = (offs % 2) == 0
    pj = offs ^ 1

    for kk in tl.range(2, BLOCK_SIZE, 2):
        for jj in tl.range(kk >> 1, 0, -1):
            a = (offs ^ jj)
            va = tl.gather(v, a)
            ka = tl.gather(k, a)

            r = offs ^ pj
            asc = ((r >> jj) & 1) == 0
            # a_swap: lower-position element should move down (swap when asc and v[a]<v,
            # or tie where a holds the smaller original index)
            a_swap = asc & ((va < v) | ((va == v) & (ka < k)))
            # b_swap: higher-position element should move up (swap when asc and v< v[a])
            b_swap = asc & ((v < va) | ((v == va) & (k < ka)))

            v = tl.where(ev, tl.where(a_swap, va, v), tl.where(b_swap, va, v))
            k = tl.where(ev, tl.where(a_swap, ka, k), tl.where(b_swap, ka, k))

    tl.store(out_ptr + base + offs, v, mask=mask)
    tl.store(idx_ptr + base + offs, k, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((M, N), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _erf_bitonic_sort_row[(M,)](x, out, idx, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out, idx
