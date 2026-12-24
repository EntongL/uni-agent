import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # cumsum along dim 0 (rows). Each program handles a column tile of N.
    col = tl.program_id(0)
    cols = col * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < N
    acc = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
    for row in range(0, M):
        vals = tl.load(x_ptr + row * N + cols, mask=col_mask, other=0.0)
        acc += vals
        tl.store(out_ptr + row * N + cols, acc, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, cumsum_dim):
        super().__init__()
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = 32
        grid = (triton.cdiv(N, BLOCK_N),)
        _cumsum_kernel[grid](x, out, M, N, BLOCK_M=1, BLOCK_N=BLOCK_N)
        return out
