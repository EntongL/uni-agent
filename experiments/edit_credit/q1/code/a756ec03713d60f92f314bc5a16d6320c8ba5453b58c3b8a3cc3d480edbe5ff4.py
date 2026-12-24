import torch
import triton
import triton.language as tl


@triton.jit
def _cos_pow_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr, power):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    c = tl.cos(x)
    res = tl.math.pow(c, power)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power: float):
        super().__init__()
        self.power = power

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        x_2d = x.reshape(-1)
        out_2d = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_pow_kernel[grid](x_2d, out_2d, n_elements, BLOCK_SIZE=BLOCK_SIZE, power=self.power)
        return out
