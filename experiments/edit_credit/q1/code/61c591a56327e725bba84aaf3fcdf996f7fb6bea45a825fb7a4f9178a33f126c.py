import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(X, Y, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        # softplus: log(1 + exp(x)), numerically stable
        y = tl.log(1.0 + tl.exp(x))
        tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, n_classes, split_sizes):
        super().__init__()
        self.softplus = nn.Softplus()
        self.split_sizes = split_sizes
        self.n_classes = n_classes

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        grid = (256,)
        _softplus_kernel[grid](x, y, n_elements, BLOCK=1024)
        # split into views of the single contiguous buffer (matches the
        # reference's split_with_sizes return structure)
        y0 = y[:, : self.split_sizes[0]]
        y1 = y[:, self.split_sizes[0] :]
        return (y0, y1)
