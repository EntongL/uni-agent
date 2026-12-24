import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(
    x_ptr, idx_ptr, out_ptr,
    B, N, H, S,
):
    r = tl.program_id(0)
    row = x_ptr + r * N
    base_o = out_ptr + r * S
    for k in range(0, S):
        j = tl.load(idx_ptr + k)
        a_val = tl.load(row + j)
        b_val = tl.load(row + (j + H))
        a_glu = a_val * tl.sigmoid(b_val)
        tl.store(base_o + k, a_glu)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.index = torch.arange(index_size)

    def forward(self, x):
        B = x.shape[0]
        N = self.input_size
        H = N // 2
        S = self.index_size
        idx = self.index.to(x.device)
        out = torch.empty((B, S), dtype=x.dtype, device=x.device)
        _glu_index_select_kernel[(B,)](x, idx, out, B, N, H, S)
        return out
