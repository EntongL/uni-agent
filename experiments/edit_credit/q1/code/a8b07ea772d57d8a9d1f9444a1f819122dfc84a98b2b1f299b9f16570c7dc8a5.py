import torch
import triton
import triton.language as tl


@triton.jit
def _amax_roll_cat_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    # Each program handles one row. Output row layout: [max_val, rolled(N)].
    row = tl.program_id(0)
    ocols = tl.arange(0, BLOCK_N + 1)
    omask = ocols < (N + 1)
    xrow = x_ptr + row * N

    # amax along dim=1
    nmask = ocols < N
    x = tl.load(xrow + ocols, mask=nmask, other=0.0)
    max_val = tl.max(x, axis=0)

    # rolled = x[(icol - 1) % N] for icol in 1..N  (equivalent to torch.roll(+2))
    src = (ocols - 1) % N
    rolled = tl.load(xrow + src, mask=nmask, other=0.0)

    is_max = ocols == 0
    out = tl.where(is_max, max_val, rolled)
    tl.store(out_ptr + row * (N + 1) + ocols, out, mask=omask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N + 1), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _amax_roll_cat_kernel[(M,)](
            x, out, M, N, BLOCK_N=BLOCK_N, num_warps=4
        )
        return out
