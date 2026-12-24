import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_sigmoid_kernel(x_ptr, out_ptr, total_elements, use_sigmoid, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    # Each program processes multiple tiles in a strided fashion
    tile_size = num_programs * BLOCK_SIZE
    for tile_offset in range(0, tl.cdiv(total_elements, tile_size)):
        idx = (tile_offset * num_programs + pid) * BLOCK_SIZE
        mask = idx < total_elements
        vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
        if use_sigmoid:
            result = tl.where(vals != 0, tl.sigmoid(vals), 0.0)
        else:
            result = vals
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, use_sigmoid: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.use_sigmoid = use_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        total_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 4096
        _nonzero_sigmoid_kernel[(256,)](
            x, out, total_elements, self.use_sigmoid,
            BLOCK_SIZE=BLOCK_SIZE
        )
        return out
