import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_kernel(
    x_ptr, out_ptr, N,
    TILE_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * TILE_SIZE + tl.arange(0, TILE_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.ceil(x)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super().__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        TILE_SIZE = 1024
        grid = (triton.cdiv(N, TILE_SIZE),)
        _ceil_split_cat_kernel[grid](x, out, N, TILE_SIZE=TILE_SIZE)
        return out
