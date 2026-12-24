import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_kernel_rowloop(X, Y, M, N, BLOCK_N: tl.constexpr):
    # Each program handles BLOCK_N columns and iterates row-by-row (scalar rows)
    # to compute the inclusive cumulative product along dim 0.
    pid_n = tl.program_id(0)
    col_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = col_offsets < N

    running = tl.zeros((BLOCK_N,), dtype=X.dtype.element_ty) + 1.0
    for i in range(M):
        x_row = tl.load(X + i * N + col_offsets, mask=col_mask, other=1.0)
        running = running * x_row
        tl.store(Y + i * N + col_offsets, running, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        if x.dim() == 1:
            M = x.shape[0]
            N = 1
            xb = x.unsqueeze(1)
            yb = y.unsqueeze(1)
        else:
            M = x.shape[0]
            N = x.shape[1]
            xb = x
            yb = y

        BLOCK_N = triton.next_power_of_2(max(1, N))
        grid = (triton.cdiv(N, BLOCK_N),)
        _cumprod_dim0_kernel_rowloop[grid](xb, yb, M, N, BLOCK_N=BLOCK_N)

        return y


def get_inputs():
    return [torch.randn(10, 5)]


def get_init_inputs():
    return []
