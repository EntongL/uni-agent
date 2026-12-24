import torch
import triton
import triton.language as tl


@triton.jit
def _erf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # log1p via log(1 + x)
    x = tl.log(1.0 + x)
    # erf approximation (Abramowitz & Stegun 7.1.26), odd function via where
    pos = x > 0.0
    ax = tl.where(pos, x, -x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
              - 0.284496337) * t + 0.254829592) * t)
    y = 1.0 - poly * tl.exp(-ax * ax)
    y = tl.where(pos, y, -y)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _erf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
