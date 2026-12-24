import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(x_ptr, out_ptr, n_elements,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    base = pid * BLOCK
    for offset in range(0, n_elements, num_progs * BLOCK):
        idx = base + offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.log(1.0 + tl.exp(x))
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, n_classes, split_sizes):
        super().__init__()
        self.split_sizes = split_sizes
        self.n_classes = n_classes

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _softplus_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        out = torch.split_with_sizes(out, self.split_sizes, dim=1)
        return out
