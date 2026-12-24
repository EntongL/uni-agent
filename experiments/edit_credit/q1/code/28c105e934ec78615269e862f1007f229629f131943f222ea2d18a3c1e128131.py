import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_flip_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # output[i][j] = tanh(x[M-1-i][N-1-j])
    # iterate over output rows
    row = pid
    if row < M:
        src_row = M - 1 - row
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        src_col = N - 1 - offs
        x = tl.load(x_ptr + src_row * N + src_col, mask=mask, other=0.0)
        y = tl.math.tanh(x)
        tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        _tanh_flip_kernel[(M,)](x, out, M, N, BLOCK=BLOCK)
        return out
