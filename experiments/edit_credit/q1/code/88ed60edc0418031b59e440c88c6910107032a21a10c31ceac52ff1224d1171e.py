import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, out_ptr, N, repeat,
                                   BLOCK_N: tl.constexpr):
    # x is [N, K] row-major. Sort column `col` over N rows (dim=0, ascending),
    # then repeat_interleave each sorted row `repeat` times along dim 0.
    col = tl.program_id(0)
    idx = tl.arange(0, BLOCK_N)

    # Iterative insertion sort (ascending) keeping only O(N) live values.
    for i in tl.range(1, N):
        key = tl.load(x_ptr + i * N + col)
        j = i - 1
        while j >= 0:
            v = tl.load(x_ptr + j * N + col)
            if v > key:
                tl.store(x_ptr + (j + 1) * N + col, v)
                j = j - 1
            else:
                break
        tl.store(x_ptr + (j + 1) * N + col, key)

    # Read sorted column and write to output with repeat_interleave.
    sorted_col = tl.load(x_ptr + idx * N + col)  # [BLOCK_N]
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
        out = torch.empty((N * repeat, K), device=x.device, dtype=x.dtype)
        grid = (K,)
        _sort_repeat_interleave_kernel[grid](
            x, out, N, repeat,
            BLOCK_N=N,
            num_warps=4,
        )
        return out
