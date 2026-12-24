import torch
import triton
import triton.language as tl


@triton.jit
def _floor_rem2_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    xf = tl.floor(x)
    # torch.remainder(xf, 2) = xf - 2 * floor(xf / 2)
    res = xf - 2.0 * tl.floor(xf / 2.0)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        x_f = x.reshape(-1)
        out_f = out.reshape(-1)
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _floor_rem2_kernel[grid](x_f, out_f, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
