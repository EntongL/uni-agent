import torch
import triton
import triton.language as tl


@triton.jit
def _log2_fmod_kernel(x_ptr, y_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    v = tl.log2(x)
    r = v - tl.floor(v / 2.0) * 2.0
    tl.store(y_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _log2_fmod_kernel[grid](x, y, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return y
