import torch
import triton
import triton.language as tl


@triton.jit
def _logical_and_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    res = (x > 0.5) & (x < 0.8)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, random_seed):
        super().__init__()
        torch.manual_seed(random_seed)

    def forward(self, x):
        x = torch.clone(x)
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _logical_and_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
