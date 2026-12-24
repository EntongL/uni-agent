import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_mse_kernel(
    x_ptr,
    target_ptr,
    out_isin_ptr,
    out_sq_ptr,
    n_rows,
    n_cols,
    BLOCK_R: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # x has shape [n_rows, n_cols]; target has shape [n_cols] and is broadcast
    # over the row dimension.
    #   is_in[i, j] = any over all target values of (x[i, j] == target[t])
    #   loss = mean over (i, j) of (x[i, j] - target[j])^2
    pid = tl.program_id(0)
    r_off = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_off < n_rows

    found = tl.zeros([BLOCK_R, n_cols], dtype=tl.int1)
    sq = tl.zeros([BLOCK_R, n_cols], dtype=tl.float32)

    for t0 in range(0, n_cols, BLOCK_T):
        t_off = t0 + tl.arange(0, BLOCK_T)
        t_mask = t_off < n_cols
        t_vals = tl.load(target_ptr + t_off, mask=t_mask, other=0.0)

        # x tile: [BLOCK_R, BLOCK_T]
        x_tile = tl.load(
            x_ptr + r_off[:, None] * n_cols + t_off[None, :],
            mask=r_mask[:, None] & t_mask[None, :],
            other=0.0,
        )

        # membership across the full target set: x[i, t] in target
        eq = (x_tile[:, :, None] == t_vals[None, None, :]) & t_mask[None, None, :]
        found = found | tl.max(eq.to(tl.int1), axis=2)

        # mse broadcast: x[i, j] - target[j]
        d = x_tile - t_vals[None, :]
        sq = sq + d * d

    tl.store(
        out_isin_ptr + r_off[:, None] * n_cols + tl.arange(0, n_cols)[None, :],
        found.to(tl.int8),
        mask=r_mask[:, None],
    )
    tl.store(
        out_sq_ptr + r_off[:, None] * n_cols + tl.arange(0, n_cols)[None, :],
        sq,
        mask=r_mask[:, None],
    )


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        dev = x.device
        x_flat = x.reshape(-1)
        n_cols = target.numel()
        n_rows = x_flat.numel() // n_cols

        out_isin = torch.empty(n_rows * n_cols, dtype=torch.int8, device=dev)
        out_sq = torch.empty(n_rows * n_cols, dtype=torch.float32, device=dev)

        BLOCK_R = 8
        BLOCK_T = 32
        grid = (triton.cdiv(n_rows, BLOCK_R),)
        _isin_mse_kernel[grid](
            x_flat,
            target,
            out_isin,
            out_sq,
            n_rows,
            n_cols,
            BLOCK_R=BLOCK_R,
            BLOCK_T=BLOCK_T,
        )

        is_in = out_isin.to(torch.bool).reshape(x.shape)
        loss = out_sq.sum() / (n_rows * n_cols)
        return is_in, loss
