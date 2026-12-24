import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _global_argmax_kernel(X_ptr, OUT_ptr,
                          total_elems,
                          BLOCK_SIZE: tl.constexpr):
    # Single-program kernel: load all elements, compute global argmax (flat index)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    # Load values; use -inf for out-of-bounds so they don't win argmax
    vals = tl.load(X_ptr + offs, mask=mask, other=float('-inf'))
    # Find max value
    max_val = tl.max(vals, axis=0)
    # First occurrence of max_val:
    #   inverted = where(is_max, total_elems - offs, -1)
    #   argmax = total_elems - max(inverted)
    is_max = (vals == max_val) & mask
    inverted = tl.where(is_max, total_elems - offs, -1)
    argmax_idx = total_elems - tl.max(inverted, axis=0)
    tl.store(OUT_ptr, argmax_idx)


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        # Since squeeze removes a size-1 dimension, the flat linear index is preserved.
        # We can compute global argmax directly on the original tensor's flat memory.
        total_elems = x.numel()
        x_contig = x.contiguous()
        out = torch.empty((), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(total_elems)
        _global_argmax_kernel[(1,)](
            x_contig, out,
            total_elems,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
