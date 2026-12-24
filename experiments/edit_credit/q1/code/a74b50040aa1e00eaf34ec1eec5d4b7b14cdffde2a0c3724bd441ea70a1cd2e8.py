import torch
import triton
import triton.language as tl


def _next_power_of_2(n):
    p = 1
    while p < n:
        p *= 2
    return p


@triton.jit
def _sort_and_repeat_kernel(x_ptr, out_ptr, M, N, repeat,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                            BLOCK_OUT: tl.constexpr):
    col_off = tl.arange(0, BLOCK_N)
    rows = tl.arange(0, BLOCK_M)
    mask_n = col_off < N
    # Load as [BLOCK_N, BLOCK_M] so the row axis (M) is the minor dim for tl.sort
    data_t = tl.load(x_ptr + rows[None, :] * N + col_off[:, None],
                     mask=mask_n[:, None], other=0.0)  # [BLOCK_N, BLOCK_M]
    sorted_t = tl.sort(data_t, dim=1)  # [BLOCK_N, BLOCK_M]
    sorted_data = tl.trans(sorted_t)  # [BLOCK_M, BLOCK_N]
    # repeat_interleave along dim 0 by `repeat`
    out_rows = tl.arange(0, BLOCK_OUT)
    src_rows = out_rows // repeat
    eq = (rows[:, None] == src_rows[None, :])  # [BLOCK_M, BLOCK_OUT]
    gathered = tl.sum(tl.where(eq[:, :, None], sorted_data[:, None, :], 0.0), axis=0)
    tl.store(out_ptr + out_rows[:, None] * N + col_off[None, :],
             gathered, mask=mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((M * repeat, N), dtype=x.dtype, device=x.device)
        BLOCK_M = M
        BLOCK_N = _next_power_of_2(N)
        BLOCK_OUT = M * repeat
        _sort_and_repeat_kernel[(1,)](
            x, out, M, N, repeat,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_OUT=BLOCK_OUT,
        )
        return out
