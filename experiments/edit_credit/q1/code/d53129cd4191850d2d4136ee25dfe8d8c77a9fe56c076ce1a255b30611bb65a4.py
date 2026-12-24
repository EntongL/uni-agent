import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row0 = tl.program_id(0)
    row1 = tl.program_id(1)
    col = tl.program_id(2)

    r0 = row0 * 2
    r1 = row1 * 2 + 1
    src = col
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    vals = tl.load(x_ptr + src * N + offs, mask=mask)
    vals = tl.maximum(vals, 0.0)

    tl.store(out_ptr + r0 * N + offs, vals, mask=mask)
    tl.store(out_ptr + r1 * N + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M * 2, N), dtype=x.dtype, device=x.device)
        grid = (M, M, 1)
        _relu_repeat_interleave_kernel[grid](x, out, M, N, BLOCK_SIZE=N)
        return out
