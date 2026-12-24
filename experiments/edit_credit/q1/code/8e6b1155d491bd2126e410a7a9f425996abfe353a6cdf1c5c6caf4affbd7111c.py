import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _global_argmax_kernel(X, OUT, total_elems, BLOCK_SIZE: tl.constexpr):
    # Single program loads all elements (padded to BLOCK_SIZE) and computes argmax
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elems
    vals = tl.load(X + offsets, mask=mask, other=float('-inf'))
    # argmax returns the index of the first occurrence of the max
    result_idx = tl.argmax(vals, axis=0)
    tl.store(OUT, result_idx)


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        # Squeeze the specified dim (view operation, no data movement)
        x_squeezed = torch.squeeze(x, dim=self.squeeze_dims)
        total_elems = x_squeezed.numel()

        # Allocate output for argmax result (int64 scalar)
        out = torch.empty((), dtype=torch.int64, device=x.device)

        # BLOCK_SIZE must be power of 2 >= total_elems
        BLOCK_SIZE = triton.next_power_of_2(total_elems)

        _global_argmax_kernel[(1,)](
            x_squeezed, out, total_elems,
            BLOCK_SIZE=BLOCK_SIZE
        )

        return out
