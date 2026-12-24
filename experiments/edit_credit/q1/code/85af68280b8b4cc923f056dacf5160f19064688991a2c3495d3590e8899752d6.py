import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_gather_kernel(x_ptr, index_ptr, out_ptr,
                          input_size, index_cols,
                          BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # load the row of x (input_size elements)
    cols = tl.arange(0, BLOCK)
    mask = cols < input_size
    x_row = tl.load(x_ptr + row * input_size + cols, mask=mask, other=0.0)
    x_row = tl.round(x_row)
    # load index for this row
    idx = tl.load(index_ptr + row * index_cols + cols, mask=mask, other=0)
    # gather: for each output col, pick x_row[idx[col]]
    # since input_size is small, use a where-based gather
    # x_row is [BLOCK], idx is [BLOCK]
    # result[col] = x_row[idx[col]]
    # We can do this by broadcasting: for each col c, we want x_row at position idx[c]
    # Use a reduction-free approach: since BLOCK >= input_size, we can compute
    # result = sum over k of x_row[k] * (idx == k)
    # But that's O(BLOCK^2). For small input_size=10, just do it directly.
    # Actually, simplest: load x_row as a vector, then for each output position
    # we need x_row[idx[c]]. Since we can't do dynamic indexing in Triton easily,
    # use the one-hot approach.
    # idx is [BLOCK], x_row is [BLOCK]
    # result[c] = sum_k x_row[k] * (idx[c] == k)
    # This is a mat-vec: [BLOCK, BLOCK] @ [BLOCK] but we can do it elementwise
    # Actually for small sizes, let's just use a different approach:
    # Load the entire x row, then for each output column c, the value is x_row[idx[c]]
    # In Triton, we can't do x_row[idx[c]] directly with variable indexing.
    # But we can use tl.where with a broadcast comparison.
    # Let's think differently: input_size=10, index_cols=5
    # We can load x as [BLOCK] and index as [BLOCK]
    # For output col c (0..index_cols-1): out[c] = x_rounded[index[c]]
    # Since input_size is small (10), let's just unroll via where
    # result = tl.zeros([BLOCK], dtype=x_row.dtype)
    # for k in range(input_size):  # can't do dynamic range in triton
    #     result += tl.where(idx == k, x_row[k], 0)  # can't index x_row[k]
    #
    # Alternative: since both x_row and idx are loaded as vectors of size BLOCK,
    # and we need out[c] = x_row[idx[c]], we can use a 2D approach:
    # Create a [BLOCK, BLOCK] matrix M where M[c, k] = (idx[c] == k)
    # Then out[c] = sum_k M[c, k] * x_row[k]
    # This is a matrix-vector product.
    # M = (idx[:, None] == tl.arange(0, BLOCK)[None, :])
    # out = tl.sum(M.to(x_row.dtype) * x_row[None, :], axis=1)
    k = tl.arange(0, BLOCK)
    M = (idx[:, None] == k[None, :])
    result = tl.sum(M.to(x_row.dtype) * x_row[None, :], axis=1)
    tl.store(out_ptr + row * index_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.num_classes = num_classes

    def forward(self, x, index):
        batch_size = x.shape[0]
        index_cols = index.shape[1]
        out = torch.empty(index.shape, dtype=x.dtype, device=x.device)
        BLOCK = 16  # power of 2, >= max(input_size, index_cols)
        _round_gather_kernel[(batch_size,)](
            x, index, out,
            self.input_size, index_cols,
            BLOCK=BLOCK,
        )
        return out
