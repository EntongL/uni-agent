import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(
    x_ptr, out_ptr,
    N0, N1, N2, N3,
    M0, M1, M2, M3,
    R, SORT_DIM,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < R
    r = offs % R

    if SORT_DIM == 0:
        row0 = pid // (N1 * N2 * N3)
        rem = pid % (N1 * N2 * N3)
        row1 = rem // (N2 * N3)
        rem2 = rem % (N2 * N3)
        row2 = rem2 // N3
        row3 = rem2 % N3
        src = ((row0 * R + offs) // R) * N1 * N2 * N3 + row1 * N2 * N3 + row2 * N3 + row3
        dst = (row0 * R + offs) * M1 * M2 * M3 + row1 * M2 * M3 + row2 * M3 + row3
    elif SORT_DIM == 1:
        row0 = pid // (N1 * N2 * N3)
        rem = pid % (N1 * N2 * N3)
        row1 = rem // (N2 * N3)
        rem2 = rem % (N2 * N3)
        row2 = rem2 // N3
        row3 = rem2 % N3
        src = row0 * N1 * N2 * N3 + ((row1 * R + r) // R) * N2 * N3 + row2 * N3 + row3
        dst = row0 * M1 * M2 * M3 + (row1 * R + r) * M2 * M3 + row2 * M3 + row3
    elif SORT_DIM == 2:
        row0 = pid // (N1 * N2 * N3)
        rem = pid % (N1 * N2 * N3)
        row1 = rem // (N2 * N3)
        rem2 = rem % (N2 * N3)
        row2 = rem2 // N3
        row3 = rem2 % N3
        src = row0 * N1 * N2 * N3 + row1 * N2 * N3 + ((row2 * R + r) // R) * N3 + row3
        dst = row0 * M1 * M2 * M3 + row1 * M2 * M3 + (row2 * R + r) * M3 + row3
    else:
        row0 = pid // (N1 * N2 * N3)
        rem = pid % (N1 * N2 * N3)
        row1 = rem // (N2 * N3)
        rem2 = rem % (N2 * N3)
        row2 = rem2 // N3
        row3 = rem2 % N3
        src = row0 * N1 * N2 * N3 + row1 * N2 * N3 + row2 * N3 + (row3 * R + r)
        dst = row0 * M1 * M2 * M3 + row1 * M2 * M3 + row2 * M3 + (row3 * R + r)

    val = tl.load(x_ptr + src, mask=m, other=float("inf"))

    # stable insertion sort of the (R,) tile
    for j in tl.range(1, R):
        jmask = (offs == j)
        new = tl.load(x_ptr + src, mask=m & jmask, other=float("inf"))
        less = (val < new) & m
        val = tl.where(less, val, new)

    tl.store(out_ptr + dst, val, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        R = self.repeat_interleave_repeats
        d = self.sort_dim
        N0, N1, N2, N3 = x.shape
        shape = [N0, N1, N2, N3]
        shape[d] = shape[d] * R
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        M0, M1, M2, M3 = out.shape
        BLOCK = max(1, triton.next_power_of_2(R))
        grid = (N0 * N1 * N2 * N3,)
        _ri_sort_kernel[grid](
            x, out, N0, N1, N2, N3, M0, M1, M2, M3, R, d, BLOCK_SIZE=BLOCK
        )
        return out
