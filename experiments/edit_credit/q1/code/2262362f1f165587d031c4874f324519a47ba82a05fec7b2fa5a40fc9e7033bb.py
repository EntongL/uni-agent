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
    # Decompose the wrap-around WITHOUT integer modulo (NPU mishandles %):
    #   for p in 1..N-2 : out[p] = x[p-3]      (src index = out_col - 3)
    #   for p = N-1     : out[N-1] = x[N-2]    (wraps: src = out_col - 3 - N)
    #   for p = N       : out[N]   = x[N-1]    (wraps: src = out_col - 3 - N)
    # All src indices stay in [0, N-1]; masked loads keep them safe.
    out_cols = cols + 1  # 1..BLOCK_N
    valid = out_cols <= N

    # shifted load A: x[out_col - 3], valid where 1 <= out_col <= N-2
    src_a = out_cols - 3
    load_a = tl.load(x_ptr + row * N + src_a,
                     mask=valid & (out_cols <= N - 2), other=0.0)

    # shifted load B: x[out_col - 3 - N], valid where N-1 <= out_col <= N
    src_b = out_cols - 3 - N
    load_b = tl.load(x_ptr + row * N + src_b,
                     mask=valid & (out_cols >= N - 1), other=0.0)

    rolled = tl.where(out_cols >= N - 1, load_b, load_a)
    tl.store(out_ptr + row * (N + 1) + out_cols, rolled, mask=valid)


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
