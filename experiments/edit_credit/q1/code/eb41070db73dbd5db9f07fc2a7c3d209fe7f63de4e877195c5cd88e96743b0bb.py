import torch
import triton
import triton.language as tl


@triton.jit
def _exp_sinc_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    ex = tl.exp(x)
    pi = 3.14159265358979323846264338327950288419716939937510582097494459230781640625
    px = pi * ex
    s = tl.sin(px)
    out = tl.where(px == 0.0, 1.0, s / px)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _exp_sinc_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
