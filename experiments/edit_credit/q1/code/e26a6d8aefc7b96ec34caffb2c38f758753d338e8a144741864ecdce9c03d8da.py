import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_sqrt_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    num_programs = tl.num_programs(0)
    pid = tl.program_id(0)
    tile_stride = num_programs * BLOCK_SIZE
    base = pid * BLOCK_SIZE
    while base < n_elem:
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        x = tl.load(x_ptr + offs, mask=mask)
        # sigmoid(x) = 1 / (1 + exp(-x))
        sig = 1.0 / (1.0 + tl.exp(-x))
        res = tl.sqrt(sig)
        tl.store(out_ptr + offs, res, mask=mask)
        base += tile_stride


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        # Fixed grid of 256 programs; each loops tiles of BLOCK_SIZE elements.
        grid = (256,)
        _sigmoid_sqrt_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
