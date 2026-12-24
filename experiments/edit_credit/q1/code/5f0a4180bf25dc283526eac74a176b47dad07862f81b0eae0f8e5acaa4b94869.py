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
    n_x,
    n_t,
    BLOCK_X: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # One program handles a tile of x. For each x element we test membership
    # in the (small) target set and accumulate the squared error.
    pid = tl.program_id(0)
    x_off = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    x_mask = x_off < n_x

    x_vals = tl.load(x_ptr + x_off, mask=x_mask, other=0.0)

    # Membership: is_in[i] = any_t (x[i] == target[t])
    found = tl.zeros([BLOCK_X], dtype=tl.int1)
    # Squared error accumulation over all target elements.
    sq = tl.zeros([BLOCK_X], dtype=tl.float32)

    for t0 in range(0, n_t, BLOCK_T):
        t_off = t0 + tl.arange(0, BLOCK_T)
        t_mask = t_off < n_t
        t_vals = tl.load(target_ptr + t_off, mask=t_mask, other=0.0)

        # x: [BLOCK_X, 1], t: [1, BLOCK_T]
        eq = (x_vals[:, None] == t_vals[None, :]) & t_mask[None, :]
        found = found | tl.max(eq.to(tl.int1), axis=1)

        d = x_vals[:, None] - t_vals[None, :]
        sq = sq + tl.sum(d * d, axis=1)

    tl.store(out_isin_ptr + x_off, found.to(tl.int8), mask=x_mask)
    tl.store(out_sq_ptr + x_off, sq, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        dev = x.device
        x_flat = x.reshape(-1)
        n_x = x_flat.numel()
        n_t = target.numel()

        out_isin = torch.empty(n_x, dtype=torch.int8, device=dev)
        out_sq = torch.empty(n_x, dtype=torch.float32, device=dev)

        BLOCK_X = 128
        BLOCK_T = 128
        grid = (triton.cdiv(n_x, BLOCK_X),)
        _isin_mse_kernel[grid](
            x_flat,
            target,
            out_isin,
            out_sq,
            n_x,
            n_t,
            BLOCK_X=BLOCK_X,
            BLOCK_T=BLOCK_T,
        )

        is_in = out_isin.to(torch.bool).reshape(x.shape)
        # mean squared error = mean over all (x_i - target_j)^2 pairs
        loss = out_sq.sum() / (n_x * n_t)
        return is_in, loss
