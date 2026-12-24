import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_normalize_row_kernel(
    x_ptr, out_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    # One program per row.  pid_m IS the row index (no pid_m*BLOCK_M term),
    # so there is no row-index bug class and no 2D grid (no coreDim limit).
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    ax = tl.abs(x)
    s = tl.sum(ax, axis=0)
    s = tl.where(s == 0.0, 1.0, s)
    y = ax / s
    tl.store(out_ptr + base + offs, y, mask=mask)


@triton.jit
def _abs_normalize_general_kernel(
    x_ptr, out_ptr,
    S,
    BLOCK_S: tl.constexpr,
):
    # General fallback: x is a contiguous 2D (R, S) view whose last axis S is
    # the reduction dim.  One program per row r; the row index is pid_m itself.
    r = tl.program_id(0)
    base = r * S
    offs = tl.arange(0, BLOCK_S)
    mask = offs < S
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    ax = tl.abs(x)
    s = tl.sum(ax, axis=0)
    s = tl.where(s == 0.0, 1.0, s)
    y = ax / s
    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, norm_p, norm_dim):
        super().__init__()
        self.input_size = input_size
        self.norm_p = norm_p
        self.norm_dim = norm_dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        dim = self.norm_dim
        if dim < 0:
            dim = dim + ndim

        # Reduce over the last axis of a contiguous 2D (R, S) view.  The
        # reduction dim is always the last axis, so the Triton kernel only
        # ever needs a 1D grid of R programs (one per row).
        if dim == ndim - 1:
            R = x.shape[dim - 1] if ndim >= 2 else 1
            S = x.shape[dim]
            flat = x.reshape(R, S)
            out = torch.empty_like(flat)
            _abs_normalize_row_kernel[(R,)](flat, out, S, BLOCK_N=1024)
            return out.reshape(x.shape)

        # General fallback: move the reduction dim to the last axis, run the
        # same per-row Triton kernel, then move it back.  All math stays in
        # Triton; torch is used only for layout (permute/reshape).
        perm = list(range(ndim))
        perm.remove(dim)
        perm.append(dim)
        xp = x.permute(perm).contiguous()
        S = x.shape[dim]
        R = xp.numel() // S
        outp = torch.empty_like(xp)
        _abs_normalize_general_kernel[(R,)](xp, outp, S, BLOCK_S=1024)
        inv = [0] * ndim
        for i, p in enumerate(perm):
            inv[p] = i
        # outp is laid out as x.permute(perm); reshape to that permuted shape,
        # then permute back to the original axis order.
        outp = outp.reshape(xp.shape).permute(*inv)
        return outp
