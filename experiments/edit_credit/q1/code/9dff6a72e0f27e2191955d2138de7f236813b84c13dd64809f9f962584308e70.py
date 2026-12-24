import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(
    x_ptr, idx_ptr, out_ptr,
    rows: tl.constexpr, cols: tl.constexpr, k: tl.constexpr,
):
    r = tl.program_id(0)
    idx = tl.load(idx_ptr + tl.arange(0, k))
    vals = tl.load(x_ptr + r * cols + idx)
    tl.store(out_ptr + r, tl.min(vals))


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.input_dim = input_dim
        self.index_dim = index_dim

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        _index_select_min_kernel[(x.shape[0],)](
            x, indices, out,
            rows=x.shape[0], cols=self.input_dim, k=self.index_dim,
        )
        return out
