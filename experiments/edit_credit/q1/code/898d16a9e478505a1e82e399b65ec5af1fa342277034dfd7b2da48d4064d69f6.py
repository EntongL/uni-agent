import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_mse_kernel(
    x_ptr,
    target_ptr,
    out_isin_ptr,
    out_loss_ptr,
    n_rows,
    n_cols,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # x has shape [n_rows, n_cols]; target has shape [n_cols] and is broadcast
    # over the row dimension.
    #   is_in[i, j] = any over all target values of (x[i, j] == target[t])
    #   loss = mean over (i, j) of (x[i, j] - target[j])^2
    #
    # Single fused kernel. Each program handles a block of columns and loops
    # over the rows in tiles. For every (row, col) it accumulates the squared
    # error and the membership flag; the final tl.sum over the column axis
    # gives the total sum of squared errors, from which the loss is derived.
    pid = tl.program_id(0)
    c_off = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_off < n_cols

    found = tl.zeros([BLOCK_R, BLOCK_C], dtype=tl.int1)
    sq = tl.zeros([BLOCK_R, BLOCK_C], dtype=tl.float32)

    for r0 in range(0, n_rows, BLOCK_R):
        r_off = r0 + tl.arange(0, BLOCK_R)
        r_mask = r_off < n_rows

        # x tile: [BLOCK_R, BLOCK_C]
        x_tile = tl.load(
            x_ptr + r_off[:, None] * n_cols + c_off[None, :],
            mask=r_mask[:, None] & c_mask[None, :],
            other=0.0,
        )

        # target broadcast: [BLOCK_C]
        t_tile = tl.load(target_ptr + c_off, mask=c_mask, other=0.0)

        # membership across the full target set: x[i, j] in target
        eq = (x_tile[:, :, None] == t_tile[None, None, :]) & c_mask[None, None, :]
        found = found | tl.max(eq.to(tl.int1), axis=2)

        # mse broadcast: x[i, j] - target[j]
        d = x_tile - t_tile[None, :]
        sq = sq + d * d

    r_idx = tl.arange(0, BLOCK_R)
    c_idx = tl.arange(0, BLOCK_C)
    tl.store(
        out_isin_ptr + r_idx[:, None] * n_cols + c_idx[None, :],
        found.to(tl.float32),
        mask=r_idx[:, None] < n_rows,
    )

    total = tl.sum(sq, axis=0)
    total = tl.sum(total, axis=0)
    loss = total / (n_rows * n_cols)
    tl.store(out_loss_ptr, loss)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        dev = x.device
        x_flat = x.reshape(-1)
        n_cols = target.numel()
        n_rows = x_flat.numel() // n_cols

        out_isin = torch.empty(n_rows * n_cols, dtype=torch.float32, device=dev)
        out_loss = torch.empty(1, dtype=torch.float32, device=dev)

        BLOCK_R = 16
        BLOCK_C = 16
        grid = (triton.cdiv(n_cols, BLOCK_C),)
        _isin_mse_kernel[grid](
            x_flat,
            target,
            out_isin,
            out_loss,
            n_rows,
            n_cols,
            BLOCK_R=BLOCK_R,
            BLOCK_C=BLOCK_C,
        )

        is_in = (out_isin.reshape(x.shape) != 0.0)
        loss = out_loss
        return is_in, loss
