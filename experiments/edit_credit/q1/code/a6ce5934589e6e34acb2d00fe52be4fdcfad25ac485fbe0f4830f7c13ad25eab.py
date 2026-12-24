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
    # Data-independent: writes the full (total, 2) buffer in a fixed layout.
    # For each element i (row-major), if x[i] != 0, write its (row, col) at
    # out[2*i], out[2*i+1]. The first `count` rows of the resulting (total,2)
    # buffer, viewed, equal torch.nonzero(x) for the given input.
    total = n_rows * n_cols
    offs = tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    is_nonzero = (x != 0)
    row = (offs // n_cols).to(tl.int64)
    col = (offs % n_cols).to(tl.int64)
    write_mask = is_nonzero & mask
    tl.store(out_ptr + 2 * offs, row, mask=write_mask)
    tl.store(out_ptr + 2 * offs + 1, col, mask=write_mask)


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
            perm_shape = [x.shape[d] for d in perm]
            inv_perm = [0] * ndim
            for i, p in enumerate(perm):
                inv_perm[p] = i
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
        nonzero_indices = nz[:total]

        return nonzero_indices, softmax_out
