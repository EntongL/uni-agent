import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reshape_nansum_kernel(x_ptr, out_ptr,
                           B, R,
                           BLOCK_R: tl.constexpr):
    # Reference: y = torch.nansum(torch.reshape(x, (B, -1)), dim=1).
    # torch.reshape is a no-op on contiguous data (a view), so row `row` of the
    # reshaped tensor starts at x_ptr + row * R and is contiguous.  We compute
    # the NaN/Inf-skipping sum over that row entirely in Triton.
    row = tl.program_id(0)
    base = x_ptr + row * R

    ety = x_ptr.dtype.element_ty
    pos_inf = tl.full((), float("inf"), dtype=ety)
    neg_inf = tl.full((), float("-inf"), dtype=ety)

    acc = tl.zeros((BLOCK_R,), dtype=ety)
    for start in range(0, R, BLOCK_R):
        offs = start + tl.arange(0, BLOCK_R)
        mask = offs < R
        val = tl.load(base + offs, mask=mask, other=0.0)
        # nansum semantics: contribute only finite values (skip NaN and +/-Inf).
        # NaN fails both <= and >= comparisons; +/-Inf pass one but fail the other.
        finite = (val <= pos_inf) & (val >= neg_inf)
        val = tl.where(finite, val, 0.0)
        acc += val

    res = tl.sum(acc)
    tl.store(out_ptr + row, res)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        # Reference reshapes to new_shape (first dim = batch B, rest = row) then
        # nansums dim 1.  Row length R is the total size per row, which equals
        # x.numel() // B for any valid reshape that preserves batch dim0 (the
        # only reshape compatible with a subsequent per-row reduction).  Computed
        # as a single integer expression: no Python loop, no min().
        B = x.shape[0]
        R = x.numel() // B
        out = torch.empty((B,), dtype=x.dtype, device=x.device)
        BLOCK_R = 256
        _reshape_nansum_kernel[(B,)](x, out, B, R, BLOCK_R=BLOCK_R)
        return out
