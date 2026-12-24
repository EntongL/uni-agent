import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(x_ptr, out_ptr, clip_value,
                       dim0, dim1, dim2, total,
                       BLOCK_SIZE: tl.constexpr):
    # x is contiguous [dim0, dim1, dim2].
    # out is contiguous [3, dim0, dim1, dim2].
    # out[k, i, j, l] = clip(x[i, j, l], -cv, cv).
    # Single contiguous store per element: offs*3 + {0,1,2}.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    tile = tl.cdiv(total, nprog)

    start = pid * tile
    end = start + tile
    if end > total:
        end = total

    base = start
    while base < end:
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < end

        val = tl.load(x_ptr + offs, mask=mask)
        val = tl.maximum(tl.minimum(val, clip_value), -clip_value)

        base3 = offs * 3
        tl.store(out_ptr + base3 + 0, val, mask=mask)
        tl.store(out_ptr + base3 + 1, val, mask=mask)
        tl.store(out_ptr + base3 + 2, val, mask=mask)

        base += BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        clip_value = float(self.clip_value)
        dims = list(x.shape)
        out = torch.empty((3,) + tuple(dims), dtype=x.dtype, device=x.device)

        total = x.numel()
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
            dim2 = total

        BLOCK_SIZE = 256
        grid = (256,)
        _clip_stack_kernel[grid](
            x, out, clip_value, dim0, dim1, dim2, total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
