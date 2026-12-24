import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_mse_kernel(
    x_ptr,
    target_ptr,
    out_isin_ptr,
    out_colsum_ptr,
    n_rows,
    n_cols,
    BLOCK_R: tl.constexpr,
):
    # x has shape [n_rows, n_cols]; target has shape [n_cols] and is broadcast
    # over the row dimension.
    #   is_in[i, j] = any over all target values of (x[i, j] == target[t])
    #   loss = mean over (i, j) of (x[i, j] - target[j])^2
    #
    # Each program handles one column j and loops over the rows in tiles.
    # It writes the per-row is_in flags and the per-column sum of squared
    # errors (so the loss is a simple mean of the n_cols column sums).
    j = tl.program_id(0)
    if j >= n_cols:
        return

    t_val = tl.load(target_ptr + j)

    col_found = tl.zeros([BLOCK_R], dtype=tl.int1)
    col_sq = tl.zeros([BLOCK_R], dtype=tl.float32)

    for r0 in range(0, n_rows, BLOCK_R):
        r_off = r0 + tl.arange(0, BLOCK_R)
        r_mask = r_off < n_rows
        x_col = tl.load(x_ptr + r_off * n_cols + j, mask=r_mask, other=0.0)

        # membership across the full target set: x[i, j] in target
        eq = (x_col[:, None] == t_val[None, :])
        col_found = col_found | tl.max(eq.to(tl.int1), axis=1)

        d = x_col - t_val
        col_sq = col_sq + d * d

    tl.store(
        out_isin_ptr + tl.arange(0, BLOCK_R) * n_cols + j,
        col_found.to(tl.int8),
        mask=tl.arange(0, BLOCK_R) < n_rows,
    )
    tl.store(out_colsum_ptr + j, tl.sum(col_sq, axis=0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        dev = x.device
        x_flat = x.reshape(-1)
        n_cols = target.numel()
        n_rows = x_flat.numel() // n_cols

        out_isin = torch.empty(n_rows * n_cols, dtype=torch.int8, device=dev)
        out_colsum = torch.empty(n_cols, dtype=torch.float32, device=dev)

        BLOCK_R = 64
        grid = (n_cols,)
        _isin_mse_kernel[grid](
            x_flat,
            target,
            out_isin,
            out_colsum,
            n_rows,
            n_cols,
            BLOCK_R=BLOCK_R,
        )

        is_in = out_isin.to(torch.bool).reshape(x.shape)
        loss = out_colsum.mean() / n_rows
        return is_in, loss
