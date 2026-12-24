import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softplus_floor_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # softplus(x) = log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))
    fl = tl.floor(sp)
    tl.store(OUT + offsets, fl, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1)
        n_elements = x2d.numel()
        out = torch.empty_like(x2d)
        BLOCK_SIZE = 1024
        nprog = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        _softplus_floor_kernel[(nprog,)](x2d, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
