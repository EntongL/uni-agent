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
    BIG = N * M

    vals = tl.load(x_ptr + row_off + offs_m, mask=mask_m, other=float('inf'))
    vals = tl.erf(vals)

    # All selection helpers as [BN, BM] so every operand is exactly [BN, BM]
    # (this Triton build rejects rank-1 <-> rank-2 broadcast in elementwise ops).
    joff = offs_n[:, None] * M + offs_m[None, :]
    idxv = joff // M
    valid = (offs_m[None, :] < M) & (idxv < N)
    rown = row * N + offs_n[:, None]

    chosen = tl.zeros([BN, BM], dtype=tl.int32)
    for j in tl.range(0, N):
        sel = (chosen == joff) & valid
        cur = tl.where(sel, float('inf'), vals[None, :])      # [BN, BM]
        mrow = tl.min(cur, axis=1)                             # [BN]
        cand = (cur == mrow[:, None]) & valid                  # [BN, BM]
        first = tl.min(tl.where(cand, joff, BIG), axis=1)      # [BN]
        chosen = tl.where(offs_n[:, None] == j, first[:, None], chosen)

        ymask = (offs_n[:, None] == j) & valid                 # [BN, BM], one per column
        imask = (joff == first) & valid                        # [BN, BM], one per column
        tl.store(y_ptr + rown, mrow[:, None], mask=ymask)
        tl.store(idx_ptr + rown, idxv, mask=imask)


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
