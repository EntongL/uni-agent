import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ri_cumsum_kernel(
    x_ptr, out_ptr,
    N, C,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_r = tl.arange(0, BLOCK_R)
    offs_c = tl.arange(0, BLOCK_C)
    # source rows: each source row n is repeated R times -> out rows [n*R, (n+1)*R)
    src_row = pid_n * BLOCK_R + offs_r
    src_mask = src_row < N
    src = tl.load(x_ptr + src_row[:, None] * C + offs_c[None, :],
                  mask=src_mask[:, None], other=0.0)
    acc = tl.cumsum(src, axis=0)  # (BLOCK_R, BLOCK_C): prefix over source rows
    base_row = (pid_n * BLOCK_R + offs_r) * R
    dst0 = base_row[:, None] * C + offs_c[None, :]
    for rr in tl.static_range(0, R):
        dst = dst0 + rr * C
        tl.store(out_ptr + dst, acc, mask=src_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        R = self.repeats
        out = torch.empty((N * R, C), dtype=x.dtype, device=x.device)
        BLOCK_C = 64
        BLOCK_R = 8
        grid = (triton.cdiv(N, BLOCK_R),)
        _ri_cumsum_kernel[grid](x, out, N, C,
                                R=R, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out
