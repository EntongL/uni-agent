import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _global_argmax_kernel(X_ptr, OUT_ptr,
                          total_elems,
                          BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    vals = tl.load(X_ptr + offs, mask=mask, other=float('-inf'))
    max_val = tl.max(vals, axis=0)
    is_max = (vals == max_val) & mask
    big = total_elems + 1
    idx_where_max = tl.where(is_max, offs, big)
    local_argmax = tl.min(idx_where_max, axis=0)
    tl.store(OUT_ptr, local_argmax)


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        x_squeezed = torch.squeeze(x, dim=self.squeeze_dims)
        x_flat = x_squeezed.contiguous().view(-1)
        total_elems = x_flat.numel()

        out = torch.empty((), dtype=torch.int64, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(total_elems)
        _global_argmax_kernel[(1,)](x_flat, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)

        return out
