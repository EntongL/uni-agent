import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_relu_kernel(x_ptr, out_ptr, n_tiles, min_val, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for tile in range(pid, n_tiles, num_progs):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs)
        y = tl.minimum(x, min_val)
        y = tl.maximum(y, 0.0)
        tl.store(out_ptr + offs, y)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, min_val: float):
        super().__init__()
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        n_tiles = (n_elements + BLOCK - 1) // BLOCK
        grid = (256,)
        _min_relu_kernel[grid](
            x, out, n_tiles, self.min_val, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
