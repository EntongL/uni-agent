import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(X, Out, total, num_classes, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(pid, total, nprog):
        xval = tl.load(X + base)
        col = base * num_classes
        for j in range(num_classes):
            tl.store(Out + col + j, (xval == j).to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, depth, num_classes):
        super().__init__()
        self.depth = depth
        self.num_classes = num_classes

    def forward(self, x):
        out = torch.empty(
            (*x.shape, self.num_classes),
            dtype=x.dtype,
            device=x.device,
        )
        total = x.numel()
        grid = (256,)
        _one_hot_kernel[grid](x, out, total, self.num_classes, BLOCK_SIZE=1)
        return out
