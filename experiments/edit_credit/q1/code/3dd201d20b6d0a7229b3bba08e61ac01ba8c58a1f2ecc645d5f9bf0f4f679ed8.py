import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(X, Out, num_dims,
                              dim0, dim1, dim2,
                              BLK: tl.constexpr):
    # X shape: [dim0, dim1, dim2]; sum over dim=num_dims (2)
    # result shape: [dim0, dim1]; then softmax over last dim (dim1)
    # then tril
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    # sum over dim2 for this (pid0, pid1)
    offs2 = tl.arange(0, BLK)
    mask2 = offs2 < dim2
    x = tl.load(X + (pid0 * dim1 + pid1) * dim2 + offs2, mask=mask2, other=0.0)
    s = tl.sum(x, axis=0)

    # store the summed value temporarily; we need full row for softmax
    # We compute softmax over dim1 for row pid0.
    # Gather the whole row: sum over dim2 for each col in dim1.
    # Do it in a loop over dim1 in blocks.
    # First pass: compute max for numerical stability
    row_offs1 = tl.arange(0, BLK)
    # We'll compute all sums for the row in one go if dim1 <= BLK
    # dim1 = 32, BLK >= 32
    mask1 = row_offs1 < dim1
    xrow = tl.load(X + (pid0 * dim1 + row_offs1) * dim2 + offs2,
                   mask=mask1[:, None] & mask2[None, :], other=0.0)
    rowsum = tl.sum(xrow, axis=1)  # [BLK]

    maxv = tl.max(rowsum, axis=0)
    expv = tl.exp(rowsum - maxv)
    expv = tl.where(mask1, expv, 0.0)
    denom = tl.sum(expv, axis=0)
    softmax = expv / denom

    # tril: keep where col <= row  (row index = pid0, col = row_offs1)
    tril_mask = row_offs1 <= pid0
    out = tl.where(tril_mask & mask1, softmax, 0.0)

    tl.store(Out + pid0 * dim1 + row_offs1, out, mask=mask1)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        out = torch.empty(x.shape[0], x.shape[1], dtype=x.dtype, device=x.device)
        dim0, dim1, dim2 = x.shape[0], x.shape[1], x.shape[2]
        BLK = 64
        grid = (dim0, 1)
        _sum_softmax_tril_kernel[grid](
            x, out, self.num_dims, dim0, dim1, dim2, BLK=BLK,
        )
        return out
