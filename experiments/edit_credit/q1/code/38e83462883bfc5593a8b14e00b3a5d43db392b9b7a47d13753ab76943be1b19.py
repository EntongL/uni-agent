import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    X_ptr,
    Out_ptr,
    N0,
    N1,
    clip_value,
    sx0,
    sx1,
    BLOCK_SIZE: tl.constexpr,
):
    # x: 2D tensor of shape (N0, N1) with row stride sx0, col stride sx1.
    # clip x elementwise, then broadcast to 3 stacked copies.
    # out layout: (3, N0, N1) contiguous -> out[stack, i, j] =
    #     stack * (N0 * N1) + i * N1 + j
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (N0 * N1)

    i = offs // N1
    j = offs % N1
    x = tl.load(X_ptr + i * sx0 + j * sx1, mask=mask)
    x = tl.minimum(tl.maximum(x, -clip_value), clip_value)

    vals = tl.broadcast_to(x[:, None], (BLOCK_SIZE, 3))
    out_ptrs = Out_ptr + offs[:, None] + 3 * N0 * N1 * tl.arange(0, 3)[None, :]
    tl.store(out_ptrs, vals, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        d = self.stack_dimension
        N0, N1 = x.shape
        out = torch.empty((3, N0, N1), device=x.device, dtype=x.dtype)
        total = N0 * N1
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _clip_stack_kernel[grid](
            x, out, N0, N1, self.clip_value, x.stride(0), x.stride(1),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        if d == 0:
            return out
        return out.permute(1, 2, 0).contiguous()
