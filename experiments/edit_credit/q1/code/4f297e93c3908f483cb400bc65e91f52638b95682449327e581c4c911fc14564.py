import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_argmax_kernel(X_ptr, OUT_ptr, total_elems, BLOCK_SIZE: tl.constexpr):
    # Global argmax over flat tensor data (squeeze of size-1 dim doesn't change flat layout)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elems
    vals = tl.load(X_ptr + offsets, mask=mask, other=float('-inf'))
    best_idx = tl.argmax(vals, 0)
    tl.store(OUT_ptr, best_idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        # squeeze of a size-1 dimension does not change the underlying flat data,
        # so global argmax over x gives the same flat index as over squeezed x.
        total_elems = x.numel()
        out = torch.empty((), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(total_elems)
        _squeeze_argmax_kernel[(1,)](x, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out
