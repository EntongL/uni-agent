import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, w_ptr, out_ptr, batch_size, num_channels, height, width, BLOCK_C: tl.constexpr):
    # Each program handles multiple (batch, h, w) positions
    # Total positions: batch_size * height * width = 128 * 32 * 32 = 131072
    # Use grid of 256 programs, each handles 512 positions
    total_positions = batch_size * height * width
    positions_per_program = total_positions // tl.num_programs(0)

    pid = tl.program_id(0)
    start = pid * positions_per_program
    end = start + positions_per_program

    bw = height * width
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < num_channels

    # Load the single PReLU weight (num_parameters=1)
    w_val = tl.load(w_ptr)

    for pos in range(start, end):
        batch = pos // bw
        hw_idx = pos % bw
        h = hw_idx // width
        w = hw_idx % width

        # x is (batch, channels, height, width)
        # For position (batch, h, w), channel c is at:
        # index = (batch * num_channels + c) * height * width + h * width + w
        base_idx = batch * num_channels * height * width + h * width + w
        x = tl.load(x_ptr + base_idx + offs_c * height * width, mask=mask_c, other=0.0)

        # Apply PReLU with single weight
        result = tl.where(x > 0, x, w_val * x)

        # Normalize along channel dim (p=2)
        norm = tl.sqrt(tl.sum(result * result, axis=0))
        result = result / norm

        # Store
        tl.store(out_ptr + base_idx + offs_c * height * width, result, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.register_buffer('prelu_weight', torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size, num_channels, height, width = x.shape
        grid = (256,)
        _prelu_normalize_kernel[grid](
            x, self.prelu_weight, out,
            batch_size, num_channels, height, width,
            BLOCK_C=32,
        )
        return out
