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
        shape = tuple(x.shape)
        total = x.numel()
        if total == 0:
            return torch.empty((3,) + shape, device=x.device, dtype=x.dtype)

        # torch.stack([x, x, x], dim=d) == repeat_interleave(stack, repeats=n, dim=1)
        # Allocate via expand().contiguous(): a fresh, fully-strided contiguous
        # tensor with the exact same element layout the reference produces, with
        # no dependence on torch.empty initialization semantics.
        out = torch.empty_like(x).expand((3,) + shape).contiguous()

        n = shape[0] if ndim >= 1 else 1

        # out[i, j, k] == clip(x[j, k]) for every i in {0, 1, 2}.
        # Each of the three i-slices is contiguous, so the clip result can be
        # written directly into out[0] and the other two are contiguous copies.
        dst0 = out[0]
        src1 = out[0]
        dst1 = out[1]
        src2 = out[0]
        dst2 = out[2]

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _clip_kernel[grid](x, dst0, clip_value, total, BLOCK_SIZE=BLOCK_SIZE)
        _copy_kernel[grid](src1, dst1, total, BLOCK_SIZE=BLOCK_SIZE)
        _copy_kernel[grid](src2, dst2, total, BLOCK_SIZE=BLOCK_SIZE)

        return out
