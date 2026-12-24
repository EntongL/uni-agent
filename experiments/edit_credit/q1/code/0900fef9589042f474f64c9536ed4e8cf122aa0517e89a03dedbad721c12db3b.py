import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, n, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.log(1.0 + tl.exp(x))
        tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, n_classes, split_sizes):
        super().__init__()
        self.n_classes = n_classes
        self.split_sizes = list(split_sizes)

    def forward(self, x):
        bsz = x.shape[0]
        total = sum(self.split_sizes)
        y = torch.empty((bsz, total), dtype=x.dtype, device=x.device)
        n = x.numel()
        grid = (256,)
        _softplus_kernel[grid](x, y, n, BLOCK=1024)
        return torch.split_with_sizes(y, self.split_sizes, dim=1)
