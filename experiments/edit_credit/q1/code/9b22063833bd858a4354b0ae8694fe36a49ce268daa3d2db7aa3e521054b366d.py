import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(x_ptr, idx_ptr, out_ptr,
                        N, D0, D1,
                        BLOCK: tl.constexpr):
    # x: (D0, N, D1) contiguous, gather along dim 1
    # idx: (D0, M, D1)
    pid0 = tl.program_id(0)
    pid2 = tl.program_id(1)
    m = tl.program_id(2)
    d0 = pid0
    d1 = pid2 * BLOCK + tl.arange(0, BLOCK)
    d1_mask = d1 < D1
    idx = tl.load(idx_ptr + (d0 * N + m) * D1 + d1, mask=d1_mask, other=0)
    val = tl.load(x_ptr + (d0 * N + idx) * D1 + d1, mask=d1_mask, other=0.0)
    tl.store(out_ptr + (d0 * N + m) * D1 + d1, val * 2.0, mask=d1_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        out = torch.empty_like(indices)
        D0, N, D1 = x.shape
        M = indices.shape[1]
        BLOCK = 32
        grid = (D0, D1 // BLOCK, M)
        _mul_gather_kernel[grid](x, indices, out, N, D0, D1, BLOCK=BLOCK)
        return out
