import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(
    x_ptr,
    out_ptr,
    n_cols,
    k,
    BLOCK: tl.constexpr,
):
    # Each program handles one row of x.  A row has shape (width, height)
    # flattened to n_cols = width * height.
    row = tl.program_id(0)
    base = x_ptr + row * n_cols

    # Masked pointer offsets for the whole row.
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols

    # Finite values; NaNs are replaced with -inf so they never win a
    # "largest" selection (mirrors torch.topk selecting NaNs first, which
    # torch.nansum then ignores).
    vals = tl.load(base + offs, mask=mask, other=float("-inf"))
    vals = tl.where(tl.isfinite(vals), vals, float("-inf"))

    # Iteratively select the top-k largest finite values and sum them.
    total = tl.zeros((), dtype=tl.float32)
    for _ in range(k):
        m = tl.max(vals, axis=0)
        total += m
        # Remove the chosen maximum (only the first occurrence) so the next
        # iteration picks the next-largest value.
        chosen = vals == m
        idx_first = tl.min(tl.where(chosen, offs, BLOCK), axis=0)
        vals = tl.where(offs == idx_first, float("-inf"), vals)

    tl.store(out_ptr + row, total)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        # x: (batch, width, height)
        x2 = x.contiguous()
        B = x2.shape[0]
        n_cols = x2.numel() // B
        out = torch.empty(B, dtype=x2.dtype, device=x2.device)

        BLOCK = triton.next_power_of_2(n_cols)
        _topk_nansum_kernel[(B,)](x2, out, n_cols, self.k, BLOCK=BLOCK)
        return out
