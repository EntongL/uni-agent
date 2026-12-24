import torch
import triton
import triton.language as tl


@triton.jit
def _logical_and_range_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    result = tl.logical_and(x > 0.5, x < 0.8)
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, random_seed):
        super().__init__()
        torch.manual_seed(random_seed)

    def forward(self, x):
        x = x.contiguous()
        z = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _logical_and_range_kernel[grid](x, z, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return z
