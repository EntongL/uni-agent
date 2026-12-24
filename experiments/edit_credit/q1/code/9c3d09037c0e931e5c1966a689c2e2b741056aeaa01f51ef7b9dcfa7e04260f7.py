import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, n_elements, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.log(tl.exp(x) + 1.0)
        tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, n_classes, split_sizes):
        super().__init__()
        self.n_classes = n_classes
        self.split_sizes = split_sizes

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _softplus_kernel[grid](x, y, n_elements, BLOCK=BLOCK)
        parts = []
        offset = 0
        for size in self.split_sizes:
            parts.append(y.narrow(1, offset, size))
            offset += size
        return tuple(parts)
