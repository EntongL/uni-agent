import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_kernel(X, Out, clip_value, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, -clip_value), clip_value)
    tl.store(Out + offs, x, mask=mask)


@triton.jit
def _copy_kernel(Src, Dst, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(Src + offs, mask=mask)
    tl.store(Dst + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        clip_value = float(self.clip_value)
        d = int(self.stack_dimension)
        ndim = x.dim()
        total = x.numel()
        if total == 0:
            return torch.empty((3,) + tuple(x.shape), device=x.device, dtype=x.dtype)

        out = torch.empty((3,) + tuple(x.shape), device=x.device, dtype=x.dtype)

        # copy0 == x ; copy1 == x ; copy2 == x (torch.stack semantics)
        src0 = x
        dst0 = out[0]
        src1 = out[0]
        dst1 = out[1]
        src2 = out[0]
        dst2 = out[2]

        # When the stack dim is the last one (d == ndim-1) each copy is a
        # contiguous slice of `out`, so the clip result can be placed directly
        # into out[0] and the other copies are plain contiguous copies.
        if d == ndim - 1:
            dst0 = out[0]
            src1 = out[0]
            dst1 = out[1]
            src2 = out[0]
            dst2 = out[2]
        else:
            # Non-contiguous copies: clip into a temp, then scatter copies.
            temp = torch.empty_like(x)
            dst0 = temp
            src1 = temp
            dst1 = out[1]
            src2 = temp
            dst2 = out[2]

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _clip_kernel[grid](src0, dst0, clip_value, total, BLOCK_SIZE=BLOCK_SIZE)
        _copy_kernel[grid](src1, dst1, total, BLOCK_SIZE=BLOCK_SIZE)
        _copy_kernel[grid](src2, dst2, total, BLOCK_SIZE=BLOCK_SIZE)

        return out
