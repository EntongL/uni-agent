import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_argmax_kernel(X_ptr, OUT_ptr,
                           total_elems,
                           BLOCK_SIZE: tl.constexpr):
    # Single program loads all elements of the (logically squeezed) tensor,
    # finds global argmax (flat index of first max).
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    vals = tl.load(X_ptr + offs, mask=mask, other=float('-inf'))
    max_val = tl.max(vals, axis=0)
    is_max = (vals == max_val) & mask
    idx_masked = tl.where(is_max, offs, total_elems + 1)
    argmax_idx = tl.min(idx_masked, axis=0)
    tl.store(OUT_ptr, argmax_idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        # Squeezing a size-1 dim from a contiguous tensor preserves flat data order.
        # total_elems after squeeze equals x.numel() since the squeezed dim has size 1.
        total_elems = x.numel()
        out = torch.empty((), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(total_elems)
        _squeeze_argmax_kernel[(1,)](
            x, out,
            total_elems,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
