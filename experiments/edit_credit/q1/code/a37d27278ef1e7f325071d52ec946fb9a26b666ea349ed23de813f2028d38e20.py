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

    if SORT_DIM == 0:
        row0 = pid // (N1 * N2 * N3)
        rem = pid % (N1 * N2 * N3)
        row1 = rem // (N2 * N3)
        rem2 = rem % (N2 * N3)
        row2 = rem2 // N3
        row3 = rem2 % N3
        base_in = row0 * N1 * N2 * N3 + row1 * N2 * N3 + row2 * N3 + row3
        base_out = row0 * M1 * M2 * M3 + row1 * M2 * M3 + row2 * M3 + row3
    elif SORT_DIM == 1:
        row0 = pid // (N1 * N2 * N3)
        rem = pid % (N1 * N2 * N3)
        row1 = rem // (N2 * N3)
        rem2 = rem % (N2 * N3)
        row2 = rem2 // N3
        row3 = rem2 % N3
        base_in = row0 * N1 * N2 * N3 + row1 * N2 * N3 + row2 * N3 + row3
        base_out = row0 * M1 * M2 * M3 + row1 * M2 * M3 + row2 * M3 + row3
    elif SORT_DIM == 2:
        row0 = pid // (N1 * N2 * N3)
        rem = pid % (N1 * N2 * N3)
        row1 = rem // (N2 * N3)
        rem2 = rem % (N2 * N3)
        row2 = rem2 // N3
        row3 = rem2 % N3
        base_in = row0 * N1 * N2 * N3 + row1 * N2 * N3 + row2 * N3 + row3
        base_out = row0 * M1 * M2 * M3 + row1 * M2 * M3 + row2 * M3 + row3
    else:
        row0 = pid // (N1 * N2 * N3)
        rem = pid % (N1 * N2 * N3)
        row1 = rem // (N2 * N3)
        rem2 = rem % (N2 * N3)
        row2 = rem2 // N3
        row3 = rem2 % N3
        base_in = row0 * N1 * N2 * N3 + row1 * N2 * N3 + row2 * N3 + row3
        base_out = row0 * M1 * M2 * M3 + row1 * M2 * M3 + row2 * M3 + row3

    # repeat_interleave (block-repeat) then sort along the expanded dim.
    # For an input axis value i (one program per i):
    #   repeated block i = i * R + offs
    #   repeated block i+1 = (i+1) * R + offs
    #   sort of the 2R contiguous values -> first R = min(a,b), next R = max(a,b)
    # so write the R sorted values into the FIRST R output positions only.
    if SORT_DIM == 0:
        stride_in = N1 * N2 * N3
        stride_out = M1 * M2 * M3
    elif SORT_DIM == 1:
        stride_in = N2 * N3
        stride_out = M2 * M3
    elif SORT_DIM == 2:
        stride_in = N3
        stride_out = M3
    else:
        stride_in = 1
        stride_out = 1

    a = tl.load(x_ptr + base_in + offs * stride_in, mask=m, other=float("inf"))
    b = tl.load(x_ptr + base_in + (R + offs) * stride_in, mask=m, other=float("inf"))
    # min with stable tie-break (a before b when equal)
    first = tl.where(a <= b, a, b)
    # max with stable tie-break (a before b when equal)
    second = tl.where(a <= b, b, a)

    tl.store(out_ptr + base_out + offs * stride_out, first, mask=m)
    tl.store(out_ptr + base_out + (R + offs) * stride_out, second, mask=m)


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
