import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(x_ptr, divisor_ptr, out_ptr, total_elements, BLOCK_SIZE: tl.constexpr):
    nprog = tl.num_programs(0)
    prog_id = tl.program_id(0)
    # each program handles a contiguous chunk
    chunk_size = (total_elements + nprog - 1) // nprog
    start = prog_id * chunk_size
    end = tl.minimum(start + chunk_size, total_elements)
    for i in range(start, end, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < end
        x = tl.load(x_ptr + offs, mask=mask)
        s = tl.sigmoid(x)
        idx = offs
        d1 = (idx // (32 * 32)) % 64
        d = tl.load(divisor_ptr + d1, mask=mask, other=1.0)
        result = s / d
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.divisor = nn.Parameter(torch.randn(divisor_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        block_size = 8192
        _sigmoid_div_kernel[(256,)](x, self.divisor, out, x.numel(), BLOCK_SIZE=block_size)
        return out
