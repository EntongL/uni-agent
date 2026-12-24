import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_argmax_kernel(X_ptr, OUT_ptr,
                           total_elems,
                           BLOCK_SIZE: tl.constexpr):
    # Single-program kernel: load all elements, compute global argmax (flat index)
    pid = tl.program_id(0)
    # We only use one program (grid=1)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    # Load values; use -inf for out-of-bounds so they don't win argmax
    vals = tl.load(X_ptr + offs, mask=mask, other=float('-inf'))
    # Find max value and its index
    max_val = tl.max(vals, axis=0)
    # argmax: first occurrence of max_val
    # Create a mask where vals == max_val, then find the first True index
    is_max = (vals == max_val) & mask
    # Use a cumulative approach: argmax = sum of (is_max) before this position...
    # Actually simpler: multiply index by is_max, take max of (index where is_max, else -1)
    # But we want the FIRST occurrence.
    # Trick: for first occurrence, we can do:
    #   inverted = tl.where(is_max, total_elems - offs, -1)
    #   argmax = total_elems - tl.max(inverted)
    # This gives the smallest offs where is_max is True.
    inverted = tl.where(is_max, total_elems - offs, -1)
    argmax_idx = total_elems - tl.max(inverted, axis=0)
    tl.store(OUT_ptr, argmax_idx)


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        # Squeeze the specified dimension(s)
        x_squeezed = torch.squeeze(x, dim=self.squeeze_dims)
        # Flatten for global argmax
        x_flat = x_squeezed.contiguous().view(-1)
        total_elems = x_flat.numel()

        # Launch single-program Triton kernel for global argmax
        out = torch.empty((), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(total_elems)
        _squeeze_argmax_kernel[(1,)](
            x_flat, out,
            total_elems,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
