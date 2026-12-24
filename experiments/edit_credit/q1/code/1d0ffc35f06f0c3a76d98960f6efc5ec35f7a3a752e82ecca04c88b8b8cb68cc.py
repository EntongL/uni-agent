import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_sqrt_fmod_kernel(x_ptr, out_ptr, divisor, sq_channels, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = x - tl.math.floor(x / divisor) * divisor
    x = tl.sqrt(x)
    x = x - tl.math.floor(x / sq_channels) * sq_channels
    tl.store(out_ptr + offsets, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, square_root_channels):
        super().__init__()
        self.divisor = divisor
        self.square_root_channels = square_root_channels

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _fmod_sqrt_fmod_kernel[grid](x, out, self.divisor, self.square_root_channels, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
