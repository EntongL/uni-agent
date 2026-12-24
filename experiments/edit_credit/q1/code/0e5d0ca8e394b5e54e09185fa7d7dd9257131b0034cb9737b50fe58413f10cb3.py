import torch
import triton
import triton.language as tl


@triton.jit
def _logical_and_band_kernel(X, Z, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    lo = x > 0.5
    hi = x < 0.8
    out = lo & hi
    tl.store(Z + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, random_seed):
        super().__init__()
        torch.manual_seed(random_seed)

    def forward(self, x):
        z = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _logical_and_band_kernel[(grid,)](x, z, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return z
