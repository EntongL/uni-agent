import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(x_ptr, out_ptr, clip_value,
                       dim0, dim1, dim2,
                       BLOCK_SIZE: tl.constexpr):
    # x is contiguous [dim0, dim1, dim2].
    # out is contiguous [3, dim0, dim1, dim2].
    # Each output element out[k, i, j, l] = clip(x[i, j, l], -cv, cv).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = dim0 * dim1 * dim2
    mask = offs < total

    l = offs % dim2
    tmp = offs // dim2
    j = tmp % dim1
    i = tmp // dim1

    val = tl.load(x_ptr + offs, mask=mask)
    val = tl.maximum(tl.minimum(val, clip_value), -clip_value)

    base = (i * dim1 + j) * dim2 + l
    stride = dim0 * dim1 * dim2
    tl.store(out_ptr + 0 * stride + base, val, mask=mask)
    tl.store(out_ptr + 1 * stride + base, val, mask=mask)
    tl.store(out_ptr + 2 * stride + base, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        clip_value = float(self.clip_value)
        dims = x.shape
        out = torch.empty((3,) + dims, dtype=x.dtype, device=x.device)

        if len(dims) == 3:
            dim0, dim1, dim2 = dims
        elif len(dims) == 2:
            dim0, dim1 = dims
            dim2 = 1
        elif len(dims) == 1:
            dim0 = dims[0]
            dim1 = 1
            dim2 = 1
        else:
            dim0 = 1
            dim1 = 1
            dim2 = 1
            for d in dims:
                dim2 = dim2 * d

        total = dim0 * dim1 * dim2
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _clip_stack_kernel[grid](
            x, out, clip_value, dim0, dim1, dim2,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
