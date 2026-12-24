import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_row(x_ptr, out_ptr, idx_ptr,
                  M, N,
                  BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = row * N

    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    e = tl.erf(x)
    idx = offs.to(tl.int32)

    # stable ascending sort: for rank r, count how many positions j satisfy
    #   (value[j] < value[r]) or (value[j] == value[r] and j < r)
    r_idx = idx[None, :]
    r_val = e[None, :]
    j_idx = idx[:, None]
    j_val = e[:, None]
    lt = (j_val < r_val)
    le = (j_val == r_val) & (j_idx < r_idx)
    rank = tl.sum(lt.to(tl.int32) + le.to(tl.int32), axis=0)

    tl.store(out_ptr + base + rank, e, mask=mask)
    tl.store(idx_ptr + base + rank, idx, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((M, N), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _erf_sort_row[(M,)](x, out, idx, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out, idx
