import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_2dblock_kernel(
    x_ptr, out_ptr,
    N0, N1, N2, N3,
    R,
    BLOCK_SIZE: tl.constexpr,
):
    # 2D-block-repeat repeat_interleave on dim=1, then stable sort dim=1 ascending.
    #   rep[p1] = x[base + floor(p1/R)*S]  (each of the N1 input (i,j) blocks of size S=N2*N3
    #   repeated R times contiguously)
    #   sort the (N1*R) elements ascending, stable, over all j
    # Program per (n0, i, j).  S = N2*N3.  BLOCK >= R*N1.
    pid = tl.program_id(0)
    n2n3 = N2 * N3
    n1r = N1 * R

    i = pid // (N1 * N2 * N3)
    rem = pid % (N1 * N2 * N3)
    jj = rem % (N2 * N3)
    i1 = rem // (N2 * N3)
    n0 = 0

    base_in = i * N1 * n2n3 + jj
    base_out = i * (N1 * R) * n2n3 + jj

    offs = tl.arange(0, BLOCK_SIZE)
    mm = offs < n1r

    val = tl.load(x_ptr + base_in + (offs // R) * n2n3, mask=mm, other=float("inf"))

    # stable ascending insertion sort of the (N1*R,) dim-1 slice
    for j in tl.range(1, N1 * R):
        jmask = (offs == j)
        new = tl.load(x_ptr + base_in + (j // R) * n2n3, mask=mm & jmask, other=float("inf"))
        less = (val < new) & mm
        val = tl.where(less, val, new)

    tl.store(out_ptr + base_out + offs * n2n3, val, mask=mm)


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
        if d != 1:
            x = torch.repeat_interleave(x, R, dim=d)
            x, _ = torch.sort(x, dim=d, stable=self.sort_stable)
            return x
        S = N2 * N3
        BLOCK = max(1, triton.next_power_of_2(N1 * R))
        grid = (N0 * N1 * N2 * N3,)
        _ri_sort_2dblock_kernel[grid](
            x, out, N0, N1, N2, N3, R, BLOCK_SIZE=BLOCK
        )
        return out
