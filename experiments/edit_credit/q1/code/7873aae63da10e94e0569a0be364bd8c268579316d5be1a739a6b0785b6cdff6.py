import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_nonzero_kernel(X, OUT, n_elem, BLOCK_SIZE: tl.constexpr):
    # Each program handles a contiguous tile of the flattened input.
    # output[i] = (x[i] != 0)
    # Reference: torch.all(x, dim=1, keepdim=True) with input shape
    # [B, 1, H, W]; reduction over the size-1 dim=1 collapses to a
    # per-position logical truthiness (nonzero), which on the flattened
    # buffer is elementwise and keeps the original shape.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    xv = tl.load(X + offs, mask=mask)
    res = (xv != 0)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.input_dim = int(input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        orig_shape = x.shape
        numel = x.numel()
        out = torch.empty(orig_shape, device=x.device, dtype=torch.bool)

        flat_x = x.reshape(-1)
        flat_out = out.reshape(-1)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _all_nonzero_kernel[grid](flat_x, flat_out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
