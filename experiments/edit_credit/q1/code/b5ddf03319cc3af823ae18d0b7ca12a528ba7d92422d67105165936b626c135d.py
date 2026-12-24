import math
import torch
import triton
import triton.language as tl


@triton.jit
def _exp_sinc_kernel(X, Y, n_elements, PI, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    ex = tl.exp(x)
    # torch.sinc(x) = sin(pi*x)/(pi*x), with sinc(0)=1
    px = PI * ex
    s = tl.sin(px) / px
    s = tl.where(px == 0.0, 1.0, s)
    tl.store(Y + offs, s, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _exp_sinc_kernel[grid](x, y, n_elements, math.pi, BLOCK_SIZE=BLOCK_SIZE)
        return y
