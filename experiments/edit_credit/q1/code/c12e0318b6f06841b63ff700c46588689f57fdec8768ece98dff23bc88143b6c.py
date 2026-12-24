import torch
import triton
import triton.language as tl


@triton.jit
def _cos_pow_kernel(x_ptr, y_ptr, n_elements, power, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    cx = tl.cos(x)
    # torch.pow semantics for integer-valued float exponent:
    # cos(x) in [-1, 1]; even int -> nonneg via abs; odd int -> signed.
    ap = abs(cx)
    mag = tl.exp(ap * power)  # exp(log|cos| * power) matches pow(|cos|, power)
    is_even = (power + 0.5) == tl.floor(power + 0.5)
    even_p = tl.where(is_even, mag, tl.where(cx < 0, -mag, mag))
    tl.store(y_ptr + offsets, even_p, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power: float):
        super().__init__()
        self.power = power

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        x3 = x.contiguous()
        n = x3.numel()
        if n == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _cos_pow_kernel[grid](x3, out, n, self.power, BLOCK_SIZE=BLOCK_SIZE)
        return out
