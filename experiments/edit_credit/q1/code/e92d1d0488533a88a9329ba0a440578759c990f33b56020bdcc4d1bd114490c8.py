import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, OUT,
                              D,
                              R: tl.constexpr,
                              BLOCK_SIZE: tl.constexpr):
    # One program handles one (src_row, col_block) tile.
    # OUT layout: row = src_row * R + k, k in [0, R).
    # X and OUT are viewed as 2D: (N, D) and (N*R, D).
    pid = tl.program_id(0)
    block_per_row = tl.cdiv(D, BLOCK_SIZE)

    src_row = pid // block_per_row
    block_in_row = pid % block_per_row

    col_off = block_in_row * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col_mask = col_off < D

    base = src_row * D
    in_ptr = X + base + col_off
    out_row_base = (src_row * R) * D

    for k in tl.static_range(R):
        out_ptr = OUT + (out_row_base + k * D) + col_off
        v = tl.load(in_ptr, mask=col_mask)
        tl.store(out_ptr, v, mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = torch.clone(x)
        R = int(self.repeat_times)
        N = x.shape[0]
        x2d = x.view(N, -1)
        D = x2d.shape[1]
        out = torch.empty((N * R, D), device=x.device, dtype=x.dtype)
        out2d = out

        BLOCK_SIZE = 64
        block_per_row = triton.cdiv(D, BLOCK_SIZE)
        grid = (N * block_per_row,)
        _repeat_interleave_kernel[grid](
            x2d, out2d, D, R=R, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(N * R, *x.shape[1:])
