import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_square_kernel(X, Y, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < total_elements
    x = tl.load(X + block_offsets, mask=mask)
    r = tl.maximum(x, 0.0)
    y = r * r
    tl.store(Y + block_offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_reshaped = x.reshape(-1)
        total_elements = x_reshaped.numel()
        out = torch.empty_like(x)
        out_flat = out.reshape(-1)

        BLOCK_SIZE = 1024
        num_programs = triton.cdiv(total_elements, BLOCK_SIZE)
        # keep grid <= 65535
        while num_programs > 65535 and BLOCK_SIZE < total_elements:
            BLOCK_SIZE *= 2
            num_programs = triton.cdiv(total_elements, BLOCK_SIZE)

        _relu_square_kernel[(num_programs,)](x_reshaped, out_flat, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    batch_size = 16
    height = 256
    width = 256
    x = torch.randn(batch_size, height, width)
    return [x]


def get_init_inputs():
    return []
