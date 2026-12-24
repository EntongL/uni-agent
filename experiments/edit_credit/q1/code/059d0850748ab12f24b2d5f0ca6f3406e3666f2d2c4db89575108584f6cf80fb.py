import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(in_ptr, out_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
    """Row-wise softmax over the last axis.

    A fixed grid of programs is launched; each program strides through the
    rows with a step of tl.num_programs(0) so every row is processed exactly
    once.  Each row is reduced over its full width (looping in BLOCK chunks)
    to obtain the max and the sum of the exponentials, then normalised.
    """
    row = tl.program_id(0)
    step = tl.num_programs(0)

    while row < n_rows:
        base = in_ptr + row * n_cols
        out_base = out_ptr + row * n_cols

        # --- pass 1: row maximum (numerical stability) ---
        row_max = -float("inf")
        for c0 in tl.range(0, n_cols, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            mask = cols < n_cols
            vals = tl.load(base + cols, mask=mask, other=-float("inf"))
            row_max = tl.maximum(row_max, tl.max(vals))

        # --- pass 2: sum of exp(x - max) ---
        denom = 0.0
        for c0 in tl.range(0, n_cols, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            mask = cols < n_cols
            vals = tl.load(base + cols, mask=mask, other=-float("inf"))
            denom += tl.sum(tl.exp(vals - row_max))

        # --- pass 3: normalised output ---
        for c0 in tl.range(0, n_cols, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            mask = cols < n_cols
            vals = tl.load(base + cols, mask=mask, other=-float("inf"))
            out = tl.exp(vals - row_max) / denom
            tl.store(out_base + cols, out, mask=mask)

        row += step


class ModelNew(nn.Module):
    """Matmul -> dropout -> softmax, with the softmax computed in Triton.

    Dropout is the identity in evaluation mode, so the numerical target is
    ``softmax(x @ W^T + b)``.  The linear projection uses the module's own
    weight/bias (so it matches the reference exactly); the softmax reduction
    is the Triton kernel above.
    """

    def __init__(self, in_features, out_features, dropout_p):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        x = self.matmul(x)
        x = self.dropout(x)

        source = x.contiguous()
        n_rows, n_cols = source.shape
        output = torch.empty_like(source)

        grid = (256,)
        _softmax_kernel[grid](source, output, n_rows, n_cols, BLOCK=1024)
        return output
