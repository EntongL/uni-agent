import torch
import triton
import triton.language as tl


@triton.jit
def _log2_fmod_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    lx = tl.log2(x)
    res = tl.fmod(lx, 2.0)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        x_1d = x.contiguous().view(-1)
        out_1d = out.view(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_fmod_kernel[grid](x_1d, out_1d, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
