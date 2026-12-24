import torch
import triton
import triton.language as tl


@triton.jit
def _cos_pow_kernel(x_ptr, out_ptr, n_elements, power,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    c = tl.cos(x)
    ac = tl.abs(c)
    # |c|^power via exp(power * log(|c|)); guard |c| == 0 -> 0
    mag = tl.where(ac > 0.0, tl.exp(power * tl.log(ac)), 0.0)
    # sign factor for negative base: (-1)^power for integer power
    ip = tl.cos(3.141592653589793 * power)
    signfactor = tl.where(c < 0.0, ip, 1.0)
    y = mag * signfactor
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power: float):
        super().__init__()
        self.power = power

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_pow_kernel[grid](x, out, n_elements, self.power,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out
