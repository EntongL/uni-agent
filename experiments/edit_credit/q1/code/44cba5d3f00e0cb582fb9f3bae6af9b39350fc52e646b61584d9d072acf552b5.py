import torch
import triton
import triton.language as tl


@triton.jit
def _logical_and_band_kernel(X, Z, n_elements, n_progs, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    for start in range(pid * BLOCK_SIZE, n_elements, n_progs * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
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
        n_progs = 256
        _logical_and_band_kernel[n_progs](x, z, n_elements, n_progs, BLOCK_SIZE=BLOCK_SIZE)
        return z
