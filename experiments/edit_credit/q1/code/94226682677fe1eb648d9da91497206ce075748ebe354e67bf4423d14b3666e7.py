import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    x_ptr, out_ptr,
    clip_value,
    dim,
    M, N,
    OUT_DIM0, OUT_DIM1, OUT_DIM2,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * N)

    r = offs // N
    c = offs % N

    val = tl.load(x_ptr + offs, mask=mask)
    val = tl.maximum(tl.minimum(val, clip_value), -clip_value)

    # Specialize each branch via constexpr (dim == k) so only one path compiles.
    if dim == 0:
        base = (OUT_DIM1 * OUT_DIM2) * r + c
        tl.store(out_ptr + base, val, mask=mask)
        tl.store(out_ptr + OUT_DIM1 * OUT_DIM2 + base, val, mask=mask)
        tl.store(out_ptr + 2 * OUT_DIM1 * OUT_DIM2 + base, val, mask=mask)
    if dim == 1:
        base = (OUT_DIM2 * N) * r + (OUT_DIM2) * c
        tl.store(out_ptr + base, val, mask=mask)
        tl.store(out_ptr + OUT_DIM2 * N + base, val, mask=mask)
        tl.store(out_ptr + 2 * OUT_DIM2 * N + base, val, mask=mask)
    if dim == 2:
        base = (OUT_DIM0 * OUT_DIM1) * r + c
        tl.store(out_ptr + base, val, mask=mask)
        tl.store(out_ptr + OUT_DIM0 * OUT_DIM1 + base, val, mask=mask)
        tl.store(out_ptr + 2 * OUT_DIM0 * OUT_DIM1 + base, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        M, N = x.shape
        dim = self.stack_dimension
        if dim == 0:
            out = torch.empty((3, M, N), dtype=x.dtype, device=x.device)
            od0, od1, od2 = 3, M, N
        elif dim == 1:
            out = torch.empty((M, 3, N), dtype=x.dtype, device=x.device)
            od0, od1, od2 = M, 3, N
        else:
            out = torch.empty((M, N, 3), dtype=x.dtype, device=x.device)
            od0, od1, od2 = M, N, 3

        total = M * N
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _clip_stack_kernel[grid](
            x, out,
            self.clip_value,
            dim,
            M, N,
            od0, od1, od2,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
