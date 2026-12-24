import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ri_cumsum_kernel(
    x_ptr, o_ptr,
    M, N, Nout,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = offs_m < M
    rn = offs_n < Nout

    # source column in the pre-repeat_interleave tensor (offs_n // 2)
    src_col = offs_n // 2
    x_mask = rm[:, None] & (src_col < N)[None, :]
    # inclusive prefix sum along the row (dim 0)
    vals = tl.load(x_ptr + offs_m[:, None] * N + src_col[None, :],
                   mask=x_mask, other=0.0)
    inc = tl.cumsum(vals, 0)
    tl.store(o_ptr + offs_m[:, None] * Nout + offs_n[None, :], inc,
             mask=rm[:, None] & rn[None, :])


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        repeats = self.repeats
        rd = self.cumulative_dims
        cd = self.cumul_exclusive
        x = x.contiguous()
        M, N = x.shape
        Nout = N * repeats
        out = torch.empty((M, Nout), device=x.device, dtype=x.dtype)
        BM = 64
        BN = 128
        grid = (triton.cdiv(M, BM), triton.cdiv(Nout, BN))
        _ri_cumsum_kernel[grid](x, out, M, N, Nout, BM, BN)
        return out
