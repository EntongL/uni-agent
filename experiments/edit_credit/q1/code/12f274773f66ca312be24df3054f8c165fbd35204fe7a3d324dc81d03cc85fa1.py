import torch
import triton
import triton.language as tl


@triton.jit
def _log2_fmod_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # log2 via ln(x)/ln(2)
    log2x = tl.log(x) / 0.69314718055994530942
    # fmod(y, 2): y - floor(y/2)*2
    f = log2x - tl.floor(log2x / 2.0) * 2.0
    tl.store(out_ptr + offs, f, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _log2_fmod_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
