import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel_vec(
    x_ptr, out_ptr,
    M: tl.constexpr, N, R: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_j = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_j = offs_j < N
    offs_m = tl.arange(0, M)
    tile = tl.load(x_ptr + offs_m[:, None] * N + offs_j[None, :],
                   mask=mask_j[None, :], other=0.0)
    sorted_tile = tl.sort(tile, axis=0)
    for i in tl.range(0, M):
        row = tl.sum(tl.where(offs_m[:, None] == i, sorted_tile, 0.0), axis=0)
        for k in tl.range(0, R):
            tl.store(out_ptr + (i * R + k) * N + offs_j, row,
                     mask=mask_j)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)
        BLOCK_N = 32
        grid = (triton.cdiv(N, BLOCK_N),)
        _sort_repeat_interleave_kernel_vec[grid](
            x, out, M, N, R, BLOCK_N=BLOCK_N,
        )
        return out
