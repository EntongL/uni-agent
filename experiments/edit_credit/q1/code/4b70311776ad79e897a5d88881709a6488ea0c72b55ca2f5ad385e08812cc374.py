import torch
import triton
import triton.language as tl


@triton.jit
def _amax_roll_cat_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    out_stride,
    BLOCK_N: tl.constexpr,
):
    # Each program handles one row (M rows total).
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)

    # amax along dim=1
    max_val = tl.max(x, axis=0)

    # roll by shifts=2 along dim=1: out[i] = x[(i - 2) % N]
    src = (cols - 2) % N
    rolled = tl.load(x_ptr + row * N + src, mask=mask, other=0.0)

    # output row has N+1 columns: [max_val, rolled...]
    ocols = tl.arange(0, BLOCK_N + 1)
    omask = ocols < (N + 1)
    is_max = ocols == 0
    out = tl.where(is_max, max_val, rolled)
    tl.store(out_ptr + row * out_stride + ocols, out, mask=omask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N + 1), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _amax_roll_cat_kernel[(M,)](
            x,
            out,
            M,
            N,
            N + 1,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
