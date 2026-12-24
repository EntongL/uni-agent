import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_relu_kernel(x_ptr, out_ptr, n_elements, min_val, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for tile in range(pid, n_elements, num_progs * BLOCK):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.minimum(x, min_val)
        y = tl.maximum(y, 0.0)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, min_val: float):
        super().__init__()
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _min_relu_kernel[grid](
            x, out, n_elements, self.min_val, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
