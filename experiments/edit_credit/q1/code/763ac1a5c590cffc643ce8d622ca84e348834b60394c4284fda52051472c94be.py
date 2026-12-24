import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * n_cols + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    exp_sum = tl.sum(exp, axis=0)
    result = exp / exp_sum
    tl.store(out_ptr + row * n_cols + offs, result, mask=mask)


@triton.jit
def _copy_kernel(src_ptr, dst_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    v = tl.load(src_ptr + offs, mask=mask)
    tl.store(dst_ptr + offs, v, mask=mask)


@triton.jit
def _nonzero_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
    # Compact nonzero indices into out (shape [count, 2]).
    # Single program: iterate over all elements in row-major order,
    # tracking a running write position for nonzero entries.
    total = n_rows * n_cols
    write_pos = 0
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        is_nonzero = (x != 0) & mask
        # For each nonzero element, assign it the next write position.
        # Use cumulative count of nonzero flags up to this element.
        nz_prefix = tl.cumsum(is_nonzero.to(tl.int32), axis=0)
        # write index for this element = write_pos + (nz_prefix - 1) if nonzero
        write_idx = write_pos + nz_prefix - 1
        row = (offs // n_cols).to(tl.int64)
        col = (offs % n_cols).to(tl.int64)
        tl.store(out_ptr + 2 * write_idx, row, mask=is_nonzero)
        tl.store(out_ptr + 2 * write_idx + 1, col, mask=is_nonzero)
        write_pos += tl.sum(is_nonzero.to(tl.int32), axis=0)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x):
        x = x.contiguous()
        ndim = x.ndim
        last = x.shape[self.dim]
        n_rows = x.numel() // last

        if self.dim == ndim - 1:
            x2d = x.reshape(n_rows, last)
        else:
            perm = [d for d in range(ndim) if d != self.dim] + [self.dim]
            x2d = x.permute(perm).reshape(n_rows, last).contiguous()

        out2d = torch.empty_like(x2d)
        BLOCK = triton.next_power_of_2(last)
        _softmax_kernel[(n_rows,)](x2d, out2d, last, BLOCK=BLOCK)

        if self.dim == ndim - 1:
            softmax_out = out2d
        else:
            softmax_out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
            numel = x.numel()
            CB = 1024
            _copy_kernel[(triton.cdiv(numel, CB),)](out2d, softmax_out, numel, BLOCK=CB)

        total = x.numel()
        nz = torch.empty(total, 2, dtype=torch.int64, device=x.device)
        BLOCK_NZ = triton.next_power_of_2(total)
        _nonzero_kernel[(1,)](x, nz, x.shape[0] if ndim > 0 else 1,
                              x.shape[-1] if ndim > 0 else 1,
                              BLOCK=BLOCK_NZ)
        # Compact: only the first `count` rows are valid.
        count = torch.count_nonzero(x)
        nonzero_indices = nz[:count]

        return nonzero_indices, softmax_out
