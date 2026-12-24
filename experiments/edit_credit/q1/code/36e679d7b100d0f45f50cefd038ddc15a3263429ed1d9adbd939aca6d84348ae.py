import torch
import triton
import triton.language as tl


@triton.jit
def _median_roll_kernel(x_ptr, out_ptr, M, N, shift, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float('inf'))

    # Compute median of the N values in this row.
    # torch.median: for even N returns mean of two middle values, for odd the middle.
    k = N // 2
    if N % 2 == 0:
        r1 = k - 1
        r2 = k
    else:
        r1 = k
        r2 = k

    # Pairwise comparison to find order statistics.
    vi = tl.reshape(vals, (BLOCK_N, 1))
    vj = tl.reshape(vals, (1, BLOCK_N))
    less_cnt = tl.sum(tl.where(vi > vj, 1, 0), axis=1)   # # elements < vals[i]
    leq_cnt = tl.sum(tl.where(vi >= vj, 1, 0), axis=1)   # # elements <= vals[i]

    cand1 = (less_cnt <= r1) & (leq_cnt > r1)
    val1 = tl.min(tl.where(cand1, vals, float('inf')))
    cand2 = (less_cnt <= r2) & (leq_cnt > r2)
    val2 = tl.min(tl.where(cand2, vals, float('inf')))
    med = (val1 + val2) / 2.0

    # roll: out[(row - shift) mod M] = med
    dest_row = (row - shift) % M
    tl.store(out_ptr + dest_row, med)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _median_roll_kernel[(M,)](x, out, M, N, self.shift, BLOCK_N=BLOCK_N)
        return out
