import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(x_ptr, indices_ptr, out_ptr, M, N, IDX,
                             BM: tl.constexpr):
    row = tl.program_id(0)
    if row >= M:
        return
    idx = tl.load(indices_ptr + tl.arange(0, IDX))
    # x is (M, N); gather columns idx for this row
    vals = tl.load(x_ptr + row * N + idx)
    tl.store(out_ptr + row, tl.min(vals, axis=0))


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.input_dim = input_dim
        self.index_dim = index_dim

    def forward(self, x, indices):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        grid = (M,)
        _index_select_min_kernel[grid](
            x, indices, out, M, N, self.index_dim,
            BM=self.index_dim,
            num_warps=1,
        )
        return out
