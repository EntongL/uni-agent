import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_clamp_min_kernel(x_ptr, out_ptr, MIN_VALUE, n_elements,
                            BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(x_ptr + block_offset, mask=block_mask)
    xr = tl.rsqrt(x)
    xr = tl.maximum(xr, MIN_VALUE)
    tl.store(out_ptr + block_offset, xr, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value: float):
        super().__init__()
        self.min_value = min_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE: tl.constexpr = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rsqrt_clamp_min_kernel[grid](x, out, self.min_value, n_elements,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
