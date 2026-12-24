import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_copy_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    nprogs = tl.num_programs(0)
    total_blocks = tl.cdiv(n_elements, BLOCK_SIZE)
    for b in tl.range(base // BLOCK_SIZE, total_blocks, nprogs):
        offs = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        y = tl.ceil(x)
        tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super().__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        y = torch.empty_like(x)
        if n == 0:
            return y
        BLOCK_SIZE = 1024
        nprogs = 256
        _ceil_copy_kernel[(nprogs,)](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
