import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_4d_kernel(x_ptr, y_ptr, total, BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 256 programs; each loops tiles via tl.program_id stride.
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    for start in tl.range(0, total, num * BLOCK_SIZE):
        cur = start + offs
        mask = cur < total
        x = tl.load(x_ptr + cur, mask=mask)
        y = tl.ceil(x)
        tl.store(y_ptr + cur, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super().__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 1024
        NUM_PROGS = 256
        # Fixed grid of 256 programs; the kernel loops tiles internally.
        _ceil_4d_kernel[(NUM_PROGS,)](x, y, total, BLOCK_SIZE=BLOCK_SIZE)
        return y
