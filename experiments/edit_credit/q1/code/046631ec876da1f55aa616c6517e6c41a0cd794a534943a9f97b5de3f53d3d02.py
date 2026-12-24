import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_clip_kernel(x_ptr, out_ptr, n_elements, clip_min, clip_max,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.floor(x)
    x = tl.maximum(x, clip_min)
    x = tl.minimum(x, clip_max)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_min, clip_max):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _floor_clip_kernel[grid](
            x, out, n_elements,
            self.clip_min, self.clip_max,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
