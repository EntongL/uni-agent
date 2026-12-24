import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, OUT,
                              C, D,
                              R,
                              BLOCK_SIZE: tl.constexpr):
    # One program handles one (src_row, col_block) tile.
    # OUT layout: row = src_row * R + k, k in [0, R).
    pid = tl.program_id(0)
    block_per_row = tl.cdiv(D, BLOCK_SIZE)

    src_row = pid // block_per_row
    block_in_row = pid % block_per_row

    col_off = block_in_row * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col_mask = col_off < D

    base = src_row * (C * D)
    in_ptr = X + base + col_off
    out_row_base = (src_row * R) * (C * D)

    for k in tl.static_range(R):
        out_ptr = OUT + (out_row_base + k * (C * D)) + col_off
        v = tl.load(in_ptr, mask=col_mask)
        tl.store(out_ptr, v, mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = torch.clone(x)
        R = self.repeat_times
        N, C, D = x.shape
        x2d = x.view(N, C * D)
        out = torch.empty((N * R, C, D), device=x.device, dtype=x.dtype)
        out2d = out.view(N * R, C * D)

        BLOCK_SIZE = 64
        block_per_row = triton.cdiv(D, BLOCK_SIZE)
        grid = (N * block_per_row,)
        _repeat_interleave_kernel[grid](
            x2d, out2d, C, D, R, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
