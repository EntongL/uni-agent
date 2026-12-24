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
def _nonzero_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
    # Single program scans the whole (small) tensor and writes row-major
    # nonzero indices, then a count.
    total = n_rows * n_cols
    offs = tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    is_nonzero = (x != 0)
    # rank of each nonzero element among nonzero elements (row-major order)
    # count of nonzeros before position i
    cum = tl.cumsum(is_nonzero.to(tl.int32), axis=0)
    # index within nonzero list = cum - 1 for nonzero positions
    rank = cum - 1
    # write positions: out[2*rank] = row, out[2*rank+1] = col
    row = offs // n_cols
    col = offs % n_cols
    write_mask = is_nonzero & mask
    tl.store(out_ptr + 2 * rank, row, mask=write_mask)
    tl.store(out_ptr + 2 * rank + 1, col, mask=write_mask)
    # store count at the end
    count = tl.sum(is_nonzero.to(tl.int32), axis=0)
    tl.store(out_ptr + total * 2, count)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # flatten to 2D: rows x cols where the softmax dim is the last
        # reference softmax is over self.dim; here dim=0 in the example.
        # We handle general dim by permuting so that dim becomes last.
        ndim = x.ndim
        if self.dim != ndim - 1:
            perm = list(range(ndim))
            perm[self.dim], perm[ndim - 1] = perm[ndim - 1], perm[self.dim]
            x_work = x.permute(perm).contiguous()
        else:
            x_work = x
        last = x_work.shape[-1]
        front = x_work.numel() // last
        x2d = x_work.reshape(front, last)

        out = torch.empty_like(x2d)
        BLOCK = triton.next_power_of_2(last)
        _softmax_kernel[(front,)](x2d, out, last, BLOCK=BLOCK)

        # nonzero over the original tensor (row-major over flattened original)
        total = x.numel()
        BLOCK_NZ = triton.next_power_of_2(total)
        nz_out = torch.empty(total * 2 + 1, dtype=torch.int32, device=x.device)
        _nonzero_kernel[(1,)](x, nz_out, x.shape[0] if x.ndim > 0 else 1,
                              x.shape[-1] if x.ndim > 0 else 1,
                              BLOCK=BLOCK_NZ)
        count = int(nz_out[total * 2].item())
        nonzero_indices = nz_out[:count * 2].reshape(count, 2).to(torch.int64)

        # reshape softmax output back and undo permute
        out = out.reshape(x_work.shape)
        if self.dim != ndim - 1:
            inv_perm = [0] * ndim
            for i, p in enumerate(perm):
                inv_perm[p] = i
            out = out.permute(inv_perm).contiguous()

        return nonzero_indices, out
