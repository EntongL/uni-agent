import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_argmax_kernel(X_ptr, OUT_ptr,
                           total_elems,
                           BLOCK_SIZE: tl.constexpr):
    # Single program loads all elements, finds global argmax
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    vals = tl.load(X_ptr + offs, mask=mask, other=float('-inf'))
    # Find max value and its index
    max_val = tl.max(vals, axis=0)
    # argmax: first occurrence of max
    # Create a mask where vals == max_val, then find the first index
    is_max = (vals == max_val) & mask
    # Use a trick: multiply index by (1 - is_max) to zero out non-max, then min
    # Actually, let's use tl.where to set non-max to a large value, then min
    idx_masked = tl.where(is_max, offs, total_elems + 1)
    argmax_idx = tl.min(idx_masked, axis=0)
    tl.store(OUT_ptr, argmax_idx)


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        squeezed = torch.squeeze(x, dim=self.squeeze_dims)
        total_elems = squeezed.numel()
        # Make contiguous for flat indexing
        squeezed_contig = squeezed.contiguous()
        out = torch.empty((), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(total_elems)
        _squeeze_argmax_kernel[(1,)](
            squeezed_contig, out,
            total_elems,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
