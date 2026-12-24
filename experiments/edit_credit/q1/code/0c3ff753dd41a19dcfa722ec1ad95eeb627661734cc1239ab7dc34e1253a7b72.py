import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_relu_kernel(X, Y, M, N, R, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m = pid_m * R + tl.arange(0, R)
    n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    src_row = m // R
    m_mask = m < M
    n_mask = n < N

    offs = src_row[:, None] * N + n[None, :]
    mask = m_mask[:, None] & n_mask[None, :]
    vals = tl.load(X + offs, mask=mask, other=0.0)
    vals = tl.maximum(vals, 0.0)
    dst = m[:, None] * N + n[None, :]
    tl.store(Y + dst, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        R = int(self.repeat_times)
        M, N = x.shape
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 128
        grid = (M, triton.cdiv(N, BLOCK_SIZE))
        _repeat_interleave_relu_kernel[grid](x, out, M, N, R, BLOCK_SIZE=BLOCK_SIZE)
        return out
