import torch
import triton
import triton.language as tl


@triton.jit
def _exp_sinc_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    e = tl.exp(x)
    pi = 3.14159265358979323846264338327950288419716939937510582097494459230781640628620899
    pe = pi * e
    # sinc(e) = sin(pi*e)/(pi*e), with sinc(0) = 1
    s = tl.sin(pe) / pe
    s = tl.where(e == 0.0, 1.0, s)
    tl.store(out_ptr + offsets, s, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _exp_sinc_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
