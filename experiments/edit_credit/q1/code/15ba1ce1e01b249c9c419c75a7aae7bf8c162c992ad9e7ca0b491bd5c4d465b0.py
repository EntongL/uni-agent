import torch
import triton
import triton.language as tl


@triton.jit
def _log2_fmod_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.log2(x)
    # fmod(y, 2) = y - floor(y / 2) * 2  (IEEE fmod semantics)
    y = y - tl.floor(y / 2.0) * 2.0
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_fmod_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
