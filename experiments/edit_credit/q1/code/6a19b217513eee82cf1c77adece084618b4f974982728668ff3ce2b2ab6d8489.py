import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, index_ptr, out_ptr,
                             batch_size,
                             HALF_SIZE: tl.constexpr,
                             INDEX_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one batch row
    batch_idx = pid

    # Load index values: INDEX_SIZE elements
    idx_off = tl.arange(0, INDEX_SIZE)
    indices = tl.load(index_ptr + idx_off)

    # Load the two halves for this batch row
    # x layout: (batch_size, 2*HALF_SIZE)
    col_off = tl.arange(0, HALF_SIZE)
    x_first = tl.load(x_ptr + batch_idx * (2 * HALF_SIZE) + col_off)
    x_second = tl.load(x_ptr + batch_idx * (2 * HALF_SIZE) + HALF_SIZE + col_off)

    # GLU: first * sigmoid(second)
    glu_result = x_first * tl.sigmoid(x_second)  # (HALF_SIZE,)

    # Index select: result[k] = glu_result[indices[k]]
    # For each k, we need glu_result[indices[k]]
    # Since HALF_SIZE and INDEX_SIZE are small, use a comparison-based gather
    # match[i, k] = (i == indices[k])
    # result[k] = sum_i glu_result[i] * match[i, k]
    match = (col_off[:, None] == indices[None, :])  # (HALF_SIZE, INDEX_SIZE)
    result = tl.sum(glu_result[:, None] * match.to(glu_result.dtype), axis=0)  # (INDEX_SIZE,)

    tl.store(out_ptr + batch_idx * INDEX_SIZE + idx_off, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.half_size = input_size // 2
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.index_size), device=x.device, dtype=x.dtype)
        batch_size = x.shape[0]
        grid = (batch_size,)
        _glu_index_select_kernel[grid](
            x, self.index, out,
            batch_size,
            HALF_SIZE=self.half_size,
            INDEX_SIZE=self.index_size,
        )
        return out
