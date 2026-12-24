import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _global_argmax_kernel(X_ptr, OUT_ptr, total_elems, BLOCK_SIZE: tl.constexpr):
    # Single program loads all elements and finds global argmax (flat index)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elems
    vals = tl.load(X_ptr + offsets, mask=mask, other=float('-inf'))
    # argmax returns the index of the maximum value
    best_idx = tl.argmax(vals, 0)
    tl.store(OUT_ptr, best_idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        x_squeezed = torch.squeeze(x, dim=self.squeeze_dims)
        total_elems = x_squeezed.numel()
        out = torch.empty((), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(total_elems)
        _global_argmax_kernel[(1,)](x_squeezed, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out
