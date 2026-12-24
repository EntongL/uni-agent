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
def _nonzero_kernel(x_ptr, out_ptr, count_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
    # Single program scans the whole (small) tensor and writes row-major
    # nonzero indices, then the count.
    total = n_rows * n_cols
    offs = tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    is_nonzero = (x != 0)
    cum = tl.cumsum(is_nonzero.to(tl.int32), axis=0)
    rank = cum - 1
    row = offs // n_cols
    col = offs % n_cols
    write_mask = is_nonzero & mask
    tl.store(out_ptr + 2 * rank, row, mask=write_mask)
    tl.store(out_ptr + 2 * rank + 1, col, mask=write_mask)
    count = tl.sum(is_nonzero.to(tl.int32), axis=0)
    tl.store(count_ptr, count)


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
            softmax_out = out2d.reshape(x.shape)
        else:
            inv_perm = [0] * ndim
            for i, p in enumerate(perm):
                inv_perm[p] = i
            softmax_out = out2d.reshape([x.shape[d] for d in perm]).permute(inv_perm).contiguous()

        total = x.numel()
        nz_buf = torch.empty(total * 2 + 1, dtype=torch.int32, device=x.device)
        count_buf = nz_buf[total * 2:]
        BLOCK_NZ = triton.next_power_of_2(total)
        _nonzero_kernel[(1,)](x, nz_buf, count_buf,
                              x.shape[0] if ndim > 0 else 1,
                              x.shape[-1] if ndim > 0 else 1,
                              BLOCK=BLOCK_NZ)
        count = int(count_buf.item())
        nonzero_indices = nz_buf[:count * 2].reshape(count, 2).to(torch.int64)

        return nonzero_indices, softmax_out
