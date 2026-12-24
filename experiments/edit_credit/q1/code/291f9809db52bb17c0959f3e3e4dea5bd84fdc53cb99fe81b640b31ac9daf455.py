import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_argmax_kernel(X_ptr, OUT_ptr,
                           TOTAL_SQ,
                           BLOCK_SIZE: tl.constexpr):
    # Global argmax over a flat tensor of TOTAL_SQ elements.
    # The squeeze of a size-1 dimension preserves data layout,
    # so we operate directly on the original flat buffer.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL_SQ

    vals = tl.load(X_ptr + offs, mask=mask, other=float('-inf'))

    max_val = tl.max(vals)
    is_max = (vals == max_val) & mask
    sentinel = TOTAL_SQ + 1
    idx_where_max = tl.where(is_max, offs, tl.full((BLOCK_SIZE,), sentinel, dtype=offs.dtype))
    result_idx = tl.min(idx_where_max)

    tl.store(OUT_ptr, result_idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        shape = x.shape
        ndim = len(shape)

        sq_dim = self.squeeze_dims
        if isinstance(sq_dim, (tuple, list)):
            sq_dim = sq_dim[0]
        sq_dim = int(sq_dim) % ndim

        # Total elements after squeezing a size-1 dim = product of all dims
        total_sq = x.numel()

        out = torch.empty((), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(total_sq)

        _squeeze_argmax_kernel[(1,)](
            x, out,
            total_sq,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
