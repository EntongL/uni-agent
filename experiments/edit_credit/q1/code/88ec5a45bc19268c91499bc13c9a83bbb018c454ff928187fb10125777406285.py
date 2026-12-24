import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_mse_kernel(x_ptr, target_ptr, out_ptr, acc_ptr,
                     n_x, n_t,
                     BLOCK_X: tl.constexpr, BLOCK_T: tl.constexpr):
    pid = tl.program_id(0)
    x_offs = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    x_mask = x_offs < n_x
    x = tl.load(x_ptr + x_offs, mask=x_mask, other=0.0)

    # target is small; load all of it in one tile
    t_offs = tl.arange(0, BLOCK_T)
    t_mask = t_offs < n_t
    t = tl.load(target_ptr + t_offs, mask=t_mask, other=0.0)

    # x[:, None] == t[None, :] -> any match along target dim
    eq = (x[:, None] == t[None, :]).to(tl.int32)
    is_in = tl.sum(eq, axis=1)
    is_in = (is_in > 0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + x_offs, is_in, mask=x_mask)

    # mse partial: (x - target[broadcast over last dim])^2
    last_idx = x_offs % n_t
    t_b = tl.load(target_ptr + last_idx, mask=x_mask, other=0.0)
    diff = x - t_b
    sq = diff * diff
    partial = tl.sum(sq, axis=0)
    tl.atomic_add(acc_ptr, partial.to(acc_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n_x = x_flat.numel()
        n_t = target.numel()

        out = torch.empty(n_x, dtype=torch.bool, device=x.device)
        acc = torch.zeros(1, dtype=x_flat.dtype, device=x.device)

        BLOCK_X = 64
        grid = triton.cdiv(n_x, BLOCK_X)
        BLOCK_T = triton.next_power_of_2(n_t)
        if BLOCK_T < 16:
            BLOCK_T = 16
        _isin_mse_kernel[(grid,)](x_flat, target, out, acc, n_x, n_t,
                                  BLOCK_X=BLOCK_X, BLOCK_T=BLOCK_T)

        loss = acc[0] / n_x
        return out.reshape(orig_shape), loss
