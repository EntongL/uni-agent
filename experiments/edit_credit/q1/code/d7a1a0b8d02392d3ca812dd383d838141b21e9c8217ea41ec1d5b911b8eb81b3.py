import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_log2_kernel(x_ptr, out_ptr, max_value, log_base, n_elements,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # total elements per program chunk loop
    # each program handles a stride of num_progs * BLOCK
    offset = pid * BLOCK
    while offset < n_elements:
        idx = tl.arange(0, BLOCK)
        mask = idx < n_elements - offset
        x = tl.load(x_ptr + offset + idx, mask=mask)
        result = tl.log2(tl.maximum(x, max_value) / log_base)
        tl.store(out_ptr + offset + idx, result, mask=mask)
        offset += num_progs * BLOCK


class ModelNew(nn.Module):
    def __init__(self, input_size, max_value, log_base):
        super().__init__()
        self.input_size = input_size
        self.max_value = max_value
        self.log_base = log_base

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 4096
        grid = (256,)
        _maximum_log2_kernel[grid](
            x, out, self.max_value, self.log_base, n_elements,
            BLOCK=BLOCK,
        )
        return out
