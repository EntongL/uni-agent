import torch
import triton
import triton.language as tl


@triton.jit
def _acos_erf_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # acos(x) = atan2(sqrt(1 - x^2), x)
    one_minus_x2 = tl.maximum(1.0 - x * x, 0.0)
    a = tl.atan2(tl.sqrt(one_minus_x2), x)
    # Abramowitz & Stegun 7.1.26 approximation of erf
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - ((((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496337) * t + 0.254829592) * t) * tl.exp(-(a * a))
    tl.store(y_ptr + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_erf_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
