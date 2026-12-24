import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, out_ptr, R, N, M,
                                    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    r = tl.program_id(0)
    # Column index block
    n_off = tl.program_id(1) * BLOCK_N
    n_idx = n_off + tl.arange(0, BLOCK_N)
    n_mask = n_idx < N

    # Load this column of length R
    rows = tl.arange(0, BLOCK_M)
    mask = rows < R
    col = tl.load(x_ptr + rows * N + n_idx, mask=mask & n_mask, other=0.0)

    # argsort along the R dimension (ascending)
    order = tl.argsort(col)
    sorted_col = tl.gather(col, order, 0)

    # repeat_interleave: output row = r * R + i*R + order[i]
    out_row = r * R + tl.arange(0, BLOCK_M) * R + order
    tl.store(out_ptr + out_row * N + n_idx,
             sorted_col, mask=(tl.arange(0, BLOCK_M) < R) & n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        R, N = x.shape
        out = torch.empty((self.repeat_interleave_dimensions * R, N),
                          dtype=x.dtype, device=x.device)
        BLOCK_M = 128
        BLOCK_N = 64
        grid = (self.repeat_interleave_dimensions, triton.cdiv(N, BLOCK_N))
        _sort_repeat_interleave_kernel[grid](
            x, out, R, N, N,
            BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M,
        )
        return out
