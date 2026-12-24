import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unsqueeze_all_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Reference: out = torch.all(torch.unsqueeze(x, dim), dim) over the
    freshly-unsqueezed size-1 axis. For a 1-D input x of length N this is a
    per-element truthiness test (x[i] != 0) producing an N-element bool tensor.

    A single program walks the flattened element range in BLOCK_SIZE tiles.
    """
    for start in tl.range(0, n_elements, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        res = (x != 0)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.unsqueeze(x, self.dim)
        xc = x.contiguous()
        out = torch.empty(x.shape[:self.dim] + x.shape[self.dim + 1:],
                          dtype=torch.bool, device=x.device)
        n_elements = out.numel()
        if n_elements == 0:
            return out
        BLOCK_SIZE = 256
        _unsqueeze_all_kernel[(1,)](xc, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
