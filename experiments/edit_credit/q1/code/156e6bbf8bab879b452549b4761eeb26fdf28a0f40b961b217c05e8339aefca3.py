import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_relu_kernel(X, OUT, repeat_times, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = m_offs < M
    n_mask = n_offs < N
    mask2d = m_mask[:, None] & n_mask[None, :]

    src_row = m_offs // repeat_times
    rptr = X + src_row[:, None] * N + n_offs[None, :]
    vals = tl.load(rptr, mask=mask2d, other=0.0)
    vals = tl.maximum(vals, 0.0)

    optr = OUT + m_offs[:, None] * N + n_offs[None, :]
    tl.store(optr, vals, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.repeat_times
        out = torch.empty((M * R, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 128
        grid = (triton.cdiv(M * R, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _repeat_interleave_relu_kernel[grid](x, out, R, M * R, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
