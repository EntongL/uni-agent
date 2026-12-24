import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    is_nan = (x != x)
    tl.store(OUT + offsets, is_nan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        x_reshaped = x.reshape(-1)
        out_reshaped = out.reshape(-1)
        n_elements = x_reshaped.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isnan_kernel[grid](x_reshaped, out_reshaped, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
