import torch
import triton
import triton.language as tl


@triton.jit
def _cos_pow_kernel(X, Y, n_elements, power, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    c = tl.cos(x)
    # torch.pow(c, power) where power is a float scalar.
    # Use pow via exp(power * log(|c|)) with sign handling to match torch.pow
    # semantics for potentially negative base and float exponent.
    out = tl.pow(c, power)
    tl.store(Y + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power: float):
        super().__init__()
        self.power = float(power)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_pow_kernel[grid](x, y, n_elements, self.power, BLOCK_SIZE=BLOCK_SIZE)
        return y
