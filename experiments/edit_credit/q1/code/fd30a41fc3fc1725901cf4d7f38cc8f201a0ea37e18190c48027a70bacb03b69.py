import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _like_maximum_log1p_kernel(
    x_ptr,
    out_ptr,
    max_val,
    log1p_scale,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    row_mask = offs_m < M
    col_mask = offs_n < N
    mask = row_mask[:, None] & col_mask[None, :]

    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0)

    # out = log1p(max(x, max_val) * log1p_scale)
    xm = tl.maximum(x, max_val)
    res = tl.log1p(xm * log1p_scale)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_val, log1p_scale):
        super().__init__()
        self.input_size = input_size
        self.max_val = float(max_val)
        self.log1p_scale = float(log1p_scale)

    def forward(self, x):
        out = torch.empty_like(x)
        x2 = x.contiguous()
        M, N = x2.shape[0], x2.shape[1]

        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _like_maximum_log1p_kernel[grid](
            x2, out,
            self.max_val, self.log1p_scale,
            M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
