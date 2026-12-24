import torch
import triton
import triton.language as tl


@triton.jit
def _median_roll_kernel(x_ptr, out_ptr, M, N, shift,
                        BLOCK_N: tl.constexpr, CHUNK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float('inf'))

    k = N // 2
    if N % 2 == 0:
        r1 = k - 1
        r2 = k
    else:
        r1 = k
        r2 = k

    less_cnt = tl.zeros((BLOCK_N,), dtype=tl.int32)
    leq_cnt = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for c in range(0, BLOCK_N, CHUNK):
        jcols = c + tl.arange(0, CHUNK)
        jmask = jcols < N
        vj = tl.load(x_ptr + row * N + jcols, mask=jmask, other=float('inf'))
        vi = tl.reshape(vals, (BLOCK_N, 1))
        vjc = tl.reshape(vj, (1, CHUNK))
        less_cnt += tl.sum(tl.where(vi > vjc, 1, 0), axis=1)
        leq_cnt += tl.sum(tl.where(vi >= vjc, 1, 0), axis=1)

    cand1 = (less_cnt <= r1) & (leq_cnt > r1)
    val1 = tl.min(tl.where(cand1, vals, float('inf')))
    cand2 = (less_cnt <= r2) & (leq_cnt > r2)
    val2 = tl.min(tl.where(cand2, vals, float('inf')))
    med = (val1 + val2) / 2.0

    # torch.roll(x, shifts=shift, dims=0): out[j] = x[(j - shift) % M]
    # so median of input row `row` lands at out[(row + shift) % M]
    dest_row = (row + shift) % M
    tl.store(out_ptr + dest_row, med)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 1), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        CHUNK = 16
        _median_roll_kernel[(M,)](x, out, M, N, self.shift,
                                  BLOCK_N=BLOCK_N, CHUNK=CHUNK)
        return out
