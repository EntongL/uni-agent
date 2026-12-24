import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reshape_nansum_kernel(X, OUT, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    base = X + row * n_cols
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for start in tl.range(0, n_cols, BLOCK_SIZE):
        idx = start + offs
        m = idx < n_cols
        val = tl.load(base + idx, mask=m, other=0.0)
        val = tl.where(tl.isnan(val), 0.0, val)
        acc += val
    total = tl.sum(acc, axis=0)
    tl.store(OUT + row, total)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        new_shape = self.new_shape
        orig_shape = x.shape
        ndim = len(new_shape)
        n_rows = new_shape[0]
        if isinstance(n_rows, (int,)) and n_rows < 0:
            n_rows = orig_shape[0]

        # total element count is invariant under reshape
        total = 1
        for s in orig_shape:
            total = total * s

        # resolve the single -1 entry in new_shape
        neg_pos = -1
        known = 1
        for i, d in enumerate(new_shape):
            if d == -1:
                neg_pos = i
            else:
                known = known * d
        if neg_pos >= 0:
            n_cols = total // known
        else:
            n_cols = total // n_rows

        x2 = x.reshape(n_rows, n_cols)

        out = torch.empty((n_rows,), dtype=x2.dtype, device=x2.device)

        BLOCK_SIZE = 128
        if n_cols <= BLOCK_SIZE:
            BLOCK_SIZE = max(16, triton.next_power_of_2(max(1, n_cols)))
        else:
            BLOCK_SIZE = min(1024, triton.next_power_of_2(n_cols))

        _reshape_nansum_kernel[(n_rows,)](
            x2, out, n_cols, BLOCK_SIZE=BLOCK_SIZE
        )

        # reshape to match reference output shape (leading dims after dim 1)
        if ndim > 2:
            out_shape = [n_rows]
            rest = list(new_shape)
            rest[1] = -1
            rest[0] = n_rows
            # output has shape new_shape with dim 1 reduced
            out_shape = [new_shape[0]] + list(new_shape[2:])
            out = out.reshape(out_shape)
        return out
