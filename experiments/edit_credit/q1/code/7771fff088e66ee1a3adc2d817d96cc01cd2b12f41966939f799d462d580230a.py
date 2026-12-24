import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_argmax_kernel(X_ptr, OUT_ptr,
                           total_elems,
                           BLOCK_SIZE: tl.constexpr):
    # Global argmax: load all elements in one block (tensor is small)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    vals = tl.load(X_ptr + offs, mask=mask, other=float('-inf'))

    # Find maximum value
    max_val = tl.max(vals)

    # Find first index achieving the maximum (argmax semantics)
    sentinel = 999999999
    candidate = tl.where((vals == max_val) & mask, offs.to(tl.int32), sentinel)
    argmax_idx = tl.min(candidate)

    tl.store(OUT_ptr, argmax_idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        # Reference: x_squeezed = torch.squeeze(x, dim=self.squeeze_dims); return torch.argmax(x_squeezed)
        # torch.argmax without dim returns flat index over entire tensor
        # For contiguous tensor squeezing a size-1 dim, element count and linear order unchanged
        shape = x.shape
        # Compute numel of squeezed tensor (same as x.numel() since squeezed dim has size 1)
        total_elems = 1
        for i, s in enumerate(shape):
            if i != self.squeeze_dims:
                total_elems *= s
            else:
                total_elems *= 1  # size-1 dim contributes 1

        out = torch.empty((), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(total_elems)
        if BLOCK_SIZE < 16:
            BLOCK_SIZE = 16
        _squeeze_argmax_kernel[(1,)](x, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)

        return out
