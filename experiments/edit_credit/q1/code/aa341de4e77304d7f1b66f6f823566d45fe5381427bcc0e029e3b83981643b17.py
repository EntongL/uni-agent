import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr, out_ptr,
    rows: tl.constexpr, cols: tl.constexpr,
    total_rows: tl.constexpr,
    repeat: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    col_off = pid * BLOCK_COLS
    col_mask = col_off + tl.arange(0, BLOCK_COLS) < cols

    row_idx = tl.arange(0, rows)
    col_idx = col_off + tl.arange(0, BLOCK_COLS)

    # Load full column(s): shape [rows, BLOCK_COLS]
    x = tl.load(x_ptr + row_idx[:, None] * cols + col_idx[None, :],
                mask=col_mask[None, :], other=0.0)

    # Stable argsort along rows (axis 0): sorted_idx[k] = original row index
    # of the k-th smallest element in the column.
    sorted_idx = tl.argsort(x, axis=0, stable=True)  # [rows, BLOCK_COLS]

    # out[out_row] = x[ sorted_idx[out_row // repeat] ]
    n_chunks = total_rows // CHUNK
    for c in range(0, n_chunks):
        out_row = c * CHUNK + tl.arange(0, CHUNK)
        src_rank = out_row // repeat                          # [CHUNK]
        # gather sorted_idx rows by src_rank: need sorted_idx[src_rank, :]
        # match over rows: [CHUNK, rows]
        gather = (row_idx[None, :] == src_rank[:, None]).to(tl.int32)  # [CHUNK, rows]
        orig_idx = tl.sum(gather[:, :, None] * sorted_idx[None, :, :], axis=1)  # [CHUNK, BLOCK_COLS]
        result = tl.load(x_ptr + orig_idx * cols + col_idx,
                         mask=col_mask[None, :], other=0.0)   # [CHUNK, BLOCK_COLS]
        tl.store(out_ptr + out_row[:, None] * cols + col_idx[None, :],
                 result, mask=col_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((rows * repeat, cols), device=x.device, dtype=x.dtype)
        BLOCK_COLS = 32
        CHUNK = 256
        grid = (cols // BLOCK_COLS,)
        _sort_and_repeat_kernel[grid](
            x, out,
            rows=rows, cols=cols,
            total_rows=rows * repeat,
            repeat=repeat,
            BLOCK_COLS=BLOCK_COLS,
            CHUNK=CHUNK,
        )
        return out
