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
    # It writes the per-row is_in flags (as 0/1) and the per-column sum of
    # squared errors, so the loss is a simple mean of the n_cols column sums.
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

    r_idx = tl.arange(0, BLOCK_R)
    tl.store(
        out_isin_ptr + r_idx * n_cols + j,
        col_found.to(tl.float32),
        mask=r_idx < n_rows,
    )
    tl.store(out_colsum_ptr + j, tl.sum(col_sq, axis=0))


@triton.jit
def _mean_kernel(
    colsum_ptr,
    out_ptr,
    n_cols,
    n_rows,
    BLOCK: tl.constexpr,
):
    # loss = (1 / (n_rows * n_cols)) * sum_j colsum[j]
    off = tl.arange(0, BLOCK)
    mask = off < n_cols
    vals = tl.load(colsum_ptr + off, mask=mask, other=0.0)
    total = tl.sum(vals, axis=0)
    loss = total / (n_rows * n_cols)
    tl.store(out_ptr, loss)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        dev = x.device
        x_flat = x.reshape(-1)
        n_cols = target.numel()
        n_rows = x_flat.numel() // n_cols

        out_isin = torch.empty(n_rows * n_cols, dtype=torch.float32, device=dev)
        out_colsum = torch.empty(n_cols, dtype=torch.float32, device=dev)
        out_loss = torch.empty(1, dtype=torch.float32, device=dev)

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

        BLOCK = triton.next_power_of_2(n_cols)
        _mean_kernel[(1,)](out_colsum, out_loss, n_cols, n_rows, BLOCK=BLOCK)

        is_in = (out_isin.reshape(x.shape) != 0.0)
        loss = out_loss
        return is_in, loss
