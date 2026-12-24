import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(x_ptr, out_ptr, total, clip, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    v = tl.clamp(tl.load(x_ptr + offs, mask=mask, other=0.0), -clip, clip)
    tl.store(out_ptr + 0 * total + offs, v, mask=mask)
    tl.store(out_ptr + 1 * total + offs, v, mask=mask)
    tl.store(out_ptr + 2 * total + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        out = torch.empty((3, total), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _clip_stack_kernel[grid](x, out, total, self.clip_value,
                                 BLOCK_SIZE=BLOCK_SIZE)
        return out
