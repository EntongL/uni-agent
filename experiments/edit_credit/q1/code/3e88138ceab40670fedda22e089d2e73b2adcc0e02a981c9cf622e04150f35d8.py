import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_kernel(x_ptr, target_ptr, out_ptr,
                 n_x, n_t,
                 BLOCK_X: tl.constexpr, BLOCK_T: tl.constexpr):
    pid = tl.program_id(0)
    x_offs = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    x_mask = x_offs < n_x
    x = tl.load(x_ptr + x_offs, mask=x_mask, other=0.0)

    # target is small (10 elements); load all of it in one tile
    t_offs = tl.arange(0, BLOCK_T)
    t_mask = t_offs < n_t
    t = tl.load(target_ptr + t_offs, mask=t_mask, other=0.0)

    # x[:, None] == t[None, :] -> any match along target dim
    eq = (x[:, None] == t[None, :])
    is_in = tl.max(tl.where(eq, 1, 0), axis=1)

    tl.store(out_ptr + x_offs, is_in.to(out_ptr.dtype.element_ty), mask=x_mask)


@triton.jit
def _mse_kernel(x_ptr, target_ptr, out_ptr,
                n_x, n_t,
                BLOCK: tl.constexpr):
    # x is [n_x] flattened; target broadcast over the last dim of x.
    # mse = mean((x - target)^2) over all x elements.
    # Each program handles a tile of x elements.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_x
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # last-dim index into target
    last_idx = offs % n_t
    t = tl.load(target_ptr + last_idx, mask=mask, other=0.0)
    diff = x - t
    sq = diff * diff
    total = tl.sum(sq, axis=0)
    # atomic add to scalar output
    tl.atomic_add(out_ptr, total.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n_x = x_flat.numel()
        n_t = target.numel()

        out = torch.empty(n_x, dtype=torch.bool, device=x.device)
        BLOCK_X = 64
        grid_x = triton.cdiv(n_x, BLOCK_X)
        BLOCK_T = max(16, triton.next_power_of_2(n_t))
        _isin_kernel[(grid_x,)](x_flat, target, out, n_x, n_t,
                                BLOCK_X=BLOCK_X, BLOCK_T=BLOCK_T)

        loss_buf = torch.zeros(1, dtype=x_flat.dtype, device=x.device)
        BLOCK = 256
        grid_mse = triton.cdiv(n_x, BLOCK)
        _mse_kernel[(grid_mse,)](x_flat, target, loss_buf, n_x, n_t,
                                 BLOCK=BLOCK)
        loss = loss_buf[0] / n_x

        return out.reshape(orig_shape), loss
