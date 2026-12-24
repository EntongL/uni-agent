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
        # The reference reshape keeps dim0 (batch) unchanged: new_shape[0] is
        # either x.shape[0] or -1, and the product of the remaining entries
        # equals x's total size.  Row length R is the plain integer product of
        # the non-batch new_shape entries (no torch op, no min()).
        ns = list(self.new_shape)
        R = 1
        for i, s in enumerate(ns):
            if i == 0:
                continue
            if s == -1:
                R = x.numel() // x.shape[0]
            else:
                R *= int(s)
        B = x.shape[0]
        out = torch.empty((B,), dtype=x.dtype, device=x.device)
        BLOCK_R = 256
        _reshape_nansum_kernel[(B,)](x, out, B, R, BLOCK_R=BLOCK_R)
        return out
