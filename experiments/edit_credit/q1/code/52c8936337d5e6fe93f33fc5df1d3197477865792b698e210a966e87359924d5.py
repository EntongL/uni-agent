import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    input_ptr, output_ptr,
    repeat_times, total_rows, rows_per_block,
    inner_size, BLOCK_INNER: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * rows_per_block
    for r in range(rows_per_block):
        out_row = row_start + r
        if out_row < total_rows:
            in_row = out_row // repeat_times
            in_base = input_ptr + in_row * inner_size
            out_base = output_ptr + out_row * inner_size
            for i in range(0, inner_size, BLOCK_INNER):
                cols = i + tl.arange(0, BLOCK_INNER)
                vals = tl.load(in_base + cols)
                tl.store(out_base + cols, vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        total_rows = x.shape[0] * self.repeat_times
        inner_size = x[0].numel()
        out = torch.empty((total_rows,) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
        BLOCK_INNER = 1024
        if inner_size <= BLOCK_INNER:
            BLOCK_INNER = triton.next_power_of_2(inner_size)
        rows_per_block = 1
        grid = (total_rows // rows_per_block,)
        _repeat_interleave_kernel[grid](x, out, self.repeat_times, total_rows, rows_per_block, inner_size, BLOCK_INNER)
        return out
