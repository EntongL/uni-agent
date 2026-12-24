import torch
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(X, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    log2x = tl.log2(x)
    result = tl.maximum(log2x, tl.zeros((), dtype=log2x.dtype) + 0.0)
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _log2_max_kernel[grid](x, out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
