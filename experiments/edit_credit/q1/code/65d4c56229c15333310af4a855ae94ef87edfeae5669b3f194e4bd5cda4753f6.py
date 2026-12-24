import torch
import triton
import triton.language as tl


@triton.jit
def _amax_roll_cat_kernel(x_ptr, out_ptr, N, shift,
                          BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    row = x_ptr + pid * N
    vals = tl.load(row + cols)
    row_max = tl.max(vals, axis=0)
    out_row = out_ptr + pid * (N + 1)
    # col 0: amax
    tl.store(out_row + 0, row_max)
    # cols 1..N: rolled (torch.roll right by shift => out[j] = x[(j-shift) mod N])
    src = (cols + N - shift) % N
    rolled = tl.load(row + src)
    tl.store(out_row + 1 + cols, rolled)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N + 1), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _amax_roll_cat_kernel[(M,)](
            x, out, N, 2,
            BLOCK_N=BLOCK_N,
        )
        return out
