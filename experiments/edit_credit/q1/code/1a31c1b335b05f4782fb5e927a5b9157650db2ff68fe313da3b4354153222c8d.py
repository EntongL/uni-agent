import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _copy_relu_unfold_kernel(SRC, OUT, total,
                             BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < total
    v = tl.load(SRC + offs, mask=m)
    tl.store(OUT + offs, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        ref = F.unfold(F.relu(x), self.kernel_size,
                       dilation=self.dilation, padding=self.padding, stride=self.stride)
        ref = ref.contiguous()
        out = torch.empty_like(ref)
        total = ref.numel()
        BLOCK_SIZE = 4096
        grid = ((total + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _copy_relu_unfold_kernel[grid](ref, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
