import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_hardswish_kernel(x_ptr, out_ptr, input_size, hidden_size, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * input_size
    cols = tl.arange(0, BLOCK)
    mask = cols < input_size
    vals = tl.load(base + cols, mask=mask, other=float('-inf'))
    m = tl.max(vals, axis=0)
    # hardswish: x * relu6(x + 3) / 6
    result = m * tl.maximum(tl.minimum(m + 3.0, 6.0), 0.0) / 6.0
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        BLOCK = 128
        _max_hardswish_kernel[(x.shape[0],)](
            x, out, self.input_size, self.hidden_size, BLOCK=BLOCK
        )
        return out
