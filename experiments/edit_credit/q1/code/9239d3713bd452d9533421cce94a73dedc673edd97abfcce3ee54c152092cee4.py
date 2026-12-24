import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_cumsum_kernel(X, Out, M, N, R,
                                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    n_offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < M

    x_ptrs = X + m_offs[:, None] * N + n_offs[None, :]
    out_ptrs = Out + (m_offs[:, None] * R) * N + n_offs[None, :]
    running = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    for i in range(0, M):
        x = tl.load(x_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
        running += x
        if i + 1 < M:
            tl.store(out_ptrs, running, mask=m_mask[:, None] & n_mask[None, :])
            out_ptrs += N
        x_ptrs += N


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        M, N = x.shape[0], x.shape[1]
        R = self.repeats
        out = torch.empty((M * R, N), device=x.device, dtype=x.dtype)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = 32
        grid = (triton.cdiv(N, BLOCK_N),)
        _repeat_interleave_cumsum_kernel[grid](
            x, out, M, N, R, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
        )
        return out
