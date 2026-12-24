import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_cumsum_kernel(X, Out, M, N, R, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    x_ptrs = X + offs[:, None] * N + pid
    c = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for i in range(0, M):
        x = tl.load(x_ptrs, mask=mask[:, None], other=0.0)
        c += x
        if i + 1 < M:
            out_row = i * R
            out_ptr0 = Out + (out_row * N + pid)
            out_ptr1 = Out + ((out_row + 1) * N + pid)
            tl.store(out_ptr0, c)
            tl.store(out_ptr1, c)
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
        BLOCK_SIZE = triton.next_power_of_2(M)
        _repeat_interleave_cumsum_kernel[(N,)](
            x, out, M, N, R, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
