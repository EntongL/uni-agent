import torch
import triton
import triton.language as tl


@triton.jit
def _amax_roll_cat_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK_N: tl.constexpr,
):
    # One program handles one row.
    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float("-inf"))

    max_val = tl.max(x, axis=0)

    # out column 0 = max_val
    tl.store(out_ptr + row * (N + 1), max_val)

    # out columns 1..N = roll(x, 2) -> out[p] = x[(p-3) % N], p in [1, N]
    # Split into two explicit shifted loads to avoid integer modulo:
    #   out[1..N-2] = x[0..N-3]
    #   out[N-1]    = x[N-2]
    #   out[N]      = x[N-1]
    # For j in 0..N-3: out[j+1] = x[j]
    m1 = cols < (N - 2)
    v1 = tl.load(x_ptr + row * N + cols, mask=m1, other=0.0)
    tl.store(out_ptr + row * (N + 1) + cols + 1, v1, mask=m1)

    # out[N-1] = x[N-2]
    tl.store(out_ptr + row * (N + 1) + (N - 1),
             tl.load(x_ptr + row * N + (N - 2)))
    # out[N] = x[N-1]
    tl.store(out_ptr + row * (N + 1) + N,
             tl.load(x_ptr + row * N + (N - 1)))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M, N + 1), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _amax_roll_cat_kernel[(M,)](
            x,
            out,
            M,
            N,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
