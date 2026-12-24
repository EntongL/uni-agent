import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _cumsum_dim0_kernel(X_ptr, Out_ptr, M, N, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)
    col_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = col_offsets < N

    acc = tl.zeros((BLOCK_N,), dtype=X_ptr.dtype.element_ty)
    for i in range(M):
        x_val = tl.load(X_ptr + i * N + col_offsets, mask=col_mask)
        acc += x_val
        tl.store(Out_ptr + i * N + col_offsets, acc, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (triton.cdiv(N, BLOCK_N),)
        _cumsum_dim0_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
