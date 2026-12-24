import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr, out_ptr,
    M, N, repeats, dim,
    BLOCK: tl.constexpr,
):
    if dim == 0:
        # Output shape: [M * repeats, N]
        row = tl.program_id(0)
        col = tl.program_id(1)
        src_row = row // repeats
        col_off = col * BLOCK + tl.arange(0, BLOCK)
        col_mask = col_off < N
        val = tl.load(x_ptr + src_row * N + col_off, mask=col_mask, other=0.0)
        tl.store(out_ptr + row * N + col_off, val, mask=col_mask)
    else:
        # dim == 1, output shape: [M, N * repeats]
        row = tl.program_id(0)
        col = tl.program_id(1)
        src_col = col // repeats
        col_off = col * BLOCK + tl.arange(0, BLOCK)
        col_mask = col_off < N * repeats
        scalar_val = tl.load(x_ptr + row * N + src_col)
        val = tl.full([BLOCK], scalar_val, dtype=x_ptr.dtype.element_ty)
        tl.store(out_ptr + row * (N * repeats) + col_off, val, mask=col_mask)


@triton.jit
def _nansum_kernel(
    x_ptr, out_ptr,
    M, N, dim,
    BLOCK: tl.constexpr,
):
    if dim == 0:
        # x shape [M, N], out shape [N]
        col = tl.program_id(0)
        col_off = col * BLOCK + tl.arange(0, BLOCK)
        col_mask = col_off < N
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for r in range(0, M):
            val = tl.load(x_ptr + r * N + col_off, mask=col_mask, other=0.0)
            val = tl.where(tl.math.isnan(val), 0.0, val)
            acc += val
        tl.store(out_ptr + col_off, acc, mask=col_mask)
    else:
        # dim == 1, x shape [M, N], out shape [M]
        row = tl.program_id(0)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for c in range(0, N):
            col_off = c * BLOCK + tl.arange(0, BLOCK)
            col_mask = col_off < N
            val = tl.load(x_ptr + row * N + col_off, mask=col_mask, other=0.0)
            val = tl.where(tl.math.isnan(val), 0.0, val)
            acc += val
        tl.store(out_ptr + row, tl.sum(acc))


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        # repeat_interleave
        if self.dim == 0:
            out_shape = (M * self.repeats, N)
        else:
            out_shape = (M, N * self.repeats)
        repeated = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        if self.dim == 0:
            grid = (M * self.repeats, triton.cdiv(N, 128))
        else:
            grid = (M, triton.cdiv(N * self.repeats, 128))
        _repeat_interleave_nansum_kernel[grid](
            x, repeated, M, N, self.repeats, self.dim, BLOCK=128
        )
        # nansum
        if self.dim == 0:
            result_shape = (N,)
        else:
            result_shape = (M,)
        result = torch.empty(result_shape, dtype=x.dtype, device=x.device)
        if self.dim == 0:
            nsum_grid = (triton.cdiv(N, 128),)
        else:
            nsum_grid = (M,)
        _nansum_kernel[nsum_grid](
            repeated, result, M, N, self.dim, BLOCK=128
        )
        return result
