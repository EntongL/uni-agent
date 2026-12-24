import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, scratch_ptr, out_ptr, N, repeat,
                                   BLOCK_N: tl.constexpr):
    # x is [N, K] row-major (read-only input). Each program handles one column.
    # Copy the column into a private scratch buffer, sort it there (ascending),
    # then write the sorted values to the output with repeat_interleave.
    col = tl.program_id(0)
    idx = tl.arange(0, BLOCK_N)

    col_vals = tl.load(x_ptr + idx * N + col)  # [BLOCK_N]
    tl.store(scratch_ptr + col * N + idx, col_vals)

    # Unrolled insertion sort (ascending) on the private scratch copy.
    # N is small (64); worst case O(N^2).
    for i in tl.range(1, N):
        key = tl.load(scratch_ptr + col * N + i)
        j = i - 1
        done = 0
        for _ in tl.range(0, i):
            if done == 0:
                v = tl.load(scratch_ptr + col * N + j)
                if v > key:
                    tl.store(scratch_ptr + col * N + (j + 1), v)
                    j = j - 1
                else:
                    done = 1
        tl.store(scratch_ptr + col * N + (j + 1), key)

    # Read sorted column and write to output with repeat_interleave.
    sorted_col = tl.load(scratch_ptr + col * N + idx)  # [BLOCK_N]
    for r in tl.range(0, repeat):
        out_row = idx * repeat + r  # [BLOCK_N]
        tl.store(out_ptr + out_row * N + col, sorted_col)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, K = x.shape
        repeat = self.repeat_interleave_dimensions
        scratch = torch.empty((K, N), device=x.device, dtype=x.dtype)
        out = torch.empty((N * repeat, K), device=x.device, dtype=x.dtype)
        grid = (K,)
        _sort_repeat_interleave_kernel[grid](
            x, scratch, out, N, repeat,
            BLOCK_N=N,
            num_warps=4,
        )
        return out
