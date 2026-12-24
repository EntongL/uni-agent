import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for base in range(pid * BLOCK, n_elements, nprogs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        # softplus: log(1 + exp(x)), numerically stable
        y = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, n_classes, split_sizes):
        super().__init__()
        self.softplus = nn.Softplus()
        self.split_sizes = list(split_sizes)
        self.n_classes = n_classes

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _softplus_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return torch.split_with_sizes(out, self.split_sizes, dim=1)
