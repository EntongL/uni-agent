import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr, out_ptr,
    rows: tl.constexpr, cols: tl.constexpr,
    total_rows: tl.constexpr,
    repeat: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    col = pid

    row_idx = tl.arange(0, rows)
    x = tl.load(x_ptr + row_idx * cols + col)  # [rows]

    # rank[i] = count of j with (x[j] < x[i]) or (x[j]==x[i] and j < i)
    xi = x[:, None]  # [rows, 1]
    xj = x[None, :]  # [1, rows]
    i_idx = row_idx[:, None]
    j_idx = row_idx[None, :]
    less = tl.sum((xj < xi).to(tl.int32), axis=1)          # [rows]
    eq_before = tl.sum(((xj == xi) & (j_idx < i_idx)).to(tl.int32), axis=1)
    rank = less + eq_before                                  # [rows]

    # sorted_x[k] = x[i] where rank[i] == k
    k_idx = tl.arange(0, rows)
    match = (rank[None, :] == k_idx[:, None]).to(tl.float32)  # [rows, rows]
    sorted_x = tl.sum(match * x[None, :], axis=1)             # [rows]

    # out[out_row] = sorted_x[out_row // repeat]
    n_chunks = total_rows // CHUNK
    for c in range(0, n_chunks):
        out_row = c * CHUNK + tl.arange(0, CHUNK)
        src_rank = out_row // repeat                          # [CHUNK]
        gather = (row_idx[None, :] == src_rank[:, None]).to(tl.float32)  # [CHUNK, rows]
        result = tl.sum(gather * sorted_x[None, :], axis=1)   # [CHUNK]
        tl.store(out_ptr + out_row * cols + col, result)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((rows * repeat, cols), device=x.device, dtype=x.dtype)
        CHUNK = 128
        grid = (cols,)
        _sort_and_repeat_kernel[grid](
            x, out,
            rows=rows, cols=cols,
            total_rows=rows * repeat,
            repeat=repeat,
            CHUNK=CHUNK,
        )
        return out
