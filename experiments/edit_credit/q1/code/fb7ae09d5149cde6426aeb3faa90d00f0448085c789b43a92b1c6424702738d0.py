import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_log2_kernel(x_ptr, out_ptr, max_value, log_base, n_elements, BLOCK_SIZE: tl.constexpr):
    num_progs = tl.num_programs(0)
    start = tl.program_id(0) * BLOCK_SIZE
    for base in tl.range(start, n_elements, num_progs * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        mx = tl.full((), max_value, dtype=x.dtype)
        x = tl.maximum(x, mx)
        x = x / log_base
        y = tl.log2(x)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_value, log_base):
        super().__init__()
        self.input_size = input_size
        self.max_value = max_value
        self.log_base = log_base

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        _maximum_log2_kernel[(256,)](
            x, out, self.max_value, self.log_base, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
