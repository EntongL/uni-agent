import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_log2_kernel(X, Out, n_elements, max_value, log_base, BLOCK_SIZE: tl.constexpr):
    for start in range(tl.num_programs(0) * BLOCK_SIZE, n_elements, tl.num_programs(0) * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        y = tl.maximum(x, max_value)
        r = tl.log2(y / log_base)
        tl.store(Out + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_value, log_base):
        super().__init__()
        self.input_size = input_size
        self.max_value = float(max_value)
        self.log_base = float(log_base)

    def forward(self, x):
        n = int(x.numel())
        out = torch.empty((n,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        _maximum_log2_kernel[(256,)](x, out, n, self.max_value, self.log_base, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape)
