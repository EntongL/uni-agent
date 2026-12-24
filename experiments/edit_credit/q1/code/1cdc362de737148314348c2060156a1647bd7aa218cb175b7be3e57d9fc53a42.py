import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_kernel(X, Out,
                 R, C,
                 clip_value,
                 BLOCK_SIZE: tl.constexpr):
    # Elementwise clip of X (R, C) into Out (R, C).
    # grid: (R, cdiv(C, BLOCK_SIZE))
    pid = tl.program_id(0)
    idx = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < C
    xval = tl.load(X + pid * C + idx, mask=mask)
    xval = tl.minimum(tl.maximum(xval, -clip_value), clip_value)
    tl.store(Out + pid * C + idx, xval, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = float(clip_value)
        self.stack_dimension = int(stack_dimension)

    def forward(self, x):
        R, C = x.shape
        x = x.contiguous()
        clipped = torch.empty((R, C), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        grid = (R, triton.cdiv(C, BLOCK_SIZE))
        _clip_kernel[grid](x, clipped, R, C, self.clip_value,
                           BLOCK_SIZE=BLOCK_SIZE)
        # Reference returns a list of three identical clipped tensors
        # (the torch.stack step is not materialised in the reference).
        return [clipped, clipped, clipped]
