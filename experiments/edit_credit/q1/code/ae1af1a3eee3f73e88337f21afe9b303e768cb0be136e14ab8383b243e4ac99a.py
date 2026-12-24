import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    clip_value,
    stack_dimension,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M * N

    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, -clip_value), clip_value)

    row = offs // N
    col = offs % N
    # out shape: (M, 3, N) if stack_dimension == 1 else (3, M, N)
    if stack_dimension == 1:
        out_base = out_ptr + row * (3 * N) + col
        tl.store(out_base + 0 * N, x, mask=mask)
        tl.store(out_base + 1 * N, x, mask=mask)
        tl.store(out_base + 2 * N, x, mask=mask)
    else:
        out_base = out_ptr + row * N + col
        tl.store(out_base + 0 * (M * N), x, mask=mask)
        tl.store(out_base + 1 * (M * N), x, mask=mask)
        tl.store(out_base + 2 * (M * N), x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        if self.stack_dimension == 1:
            out = torch.empty((M, 3, N), device=x.device, dtype=x.dtype)
        else:
            out = torch.empty((3, M, N), device=x.device, dtype=x.dtype)

        total = M * N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _clip_stack_kernel[grid](
            x,
            out,
            M,
            N,
            self.clip_value,
            self.stack_dimension,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
