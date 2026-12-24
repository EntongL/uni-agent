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
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)

    max_val = tl.max(x, axis=0)

    # out column 0 = max_val
    tl.store(out_ptr + row * (N + 1), max_val)

    # out columns 1..N = roll(x, 2) -> out[p] = x[(p-3) % N], p in [1, N]
    # Shifted gather for the bulk (1 <= p <= N-2): out[p] = x[p-3].
    out_cols = cols + 1  # 1..BLOCK_N
    valid = out_cols <= N
    bulk = valid & (out_cols <= N - 2)
    rolled = tl.load(x_ptr + row * N + (out_cols - 3), mask=bulk, other=0.0)
    tl.store(out_ptr + row * (N + 1) + out_cols, rolled, mask=bulk)

    # Wrap columns: out[N-1] = x[N-2], out[N] = x[N-1].
    # A single masked gather (no modulo, no where):
    #   src = out_cols - N - 1  ->  N-1 -> N-2,  N -> N-1
    wrap = valid & (out_cols >= N - 1)
    wrapped = tl.load(x_ptr + row * N + (out_cols - N - 1), mask=wrap, other=0.0)
    tl.store(out_ptr + row * (N + 1) + out_cols, wrapped, mask=wrap)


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
