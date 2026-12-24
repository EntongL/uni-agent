import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_clamp_cat_kernel(
    x_ptr,
    out_ptr,
    total_elements,
    min_value,
    max_value,
    BLOCK_SIZE: tl.constexpr,
):
    # Elementwise clamp across the flattened tensor.
    # split(clamp(cat)) over contiguous dim == global clamp; shape preserved by
    # writing into an identically-shaped output buffer.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.clamp(x, min_value, max_value)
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
        orig_shape = x.shape
        orig_dtype = x.dtype
        x_flat = x.reshape(-1)
        total_elements = x_flat.numel()

        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

        _split_clamp_cat_kernel[grid](
            x_flat,
            out,
            total_elements,
            self.min_value,
            self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out.reshape(orig_shape).to(orig_dtype)


def get_inputs():
    batch_size = 4
    height = 400
    width = 400
    in_channels = 3
    x = torch.randn(batch_size, in_channels, height, width)
    return [x]


def get_init_inputs():
    return [3, 100, 2, -1.0, 1.0]
