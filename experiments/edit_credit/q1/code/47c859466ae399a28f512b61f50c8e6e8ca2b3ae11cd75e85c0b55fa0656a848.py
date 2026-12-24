import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_clamp_cat_kernel(x_ptr, out_ptr, n_elements,
                            min_value, max_value,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.minimum(tl.maximum(x, min_value), max_value)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)

        BLOCK_SIZE = 1024
        num_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        NUM_PROGS = min(256, num_blocks)

        min_value = float(self.min_value)
        max_value = float(self.max_value)

        _split_clamp_cat_kernel[(NUM_PROGS,)](
            x_flat, out_flat, n_elements,
            min_value, max_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
