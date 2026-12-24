import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    src_ptr, out_ptr, n_rows, repeat_times,
    ROWS_PER_BLOCK: tl.constexpr, CHUNK: tl.constexpr,
):
    row_block_id = tl.program_id(0)
    cols_block_id = tl.program_id(1)
    row_start = row_block_id * ROWS_PER_BLOCK
    for r in range(row_start, row_start + ROWS_PER_BLOCK, 1):
        src_row = r // repeat_times
        row_off = cols_block_id * CHUNK
        cols = row_off + tl.arange(0, CHUNK)
        vals = tl.load(src_ptr + src_row * CHUNK + cols)
        tl.store(out_ptr + r * CHUNK + cols, vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        rows = x.shape[0] * self.repeat_times
        cols = 1
        for s in x.shape[1:]:
            cols *= s
        out_shape = (rows,) + tuple(x.shape[1:])
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        CHUNK = 128
        grid = (1, (cols + CHUNK - 1) // CHUNK)
        _repeat_interleave_kernel[grid](x, out, rows, self.repeat_times,
                                        ROWS_PER_BLOCK=rows, CHUNK=CHUNK)
        return out
