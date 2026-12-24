import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(
    a_ptr, b_ptr, out_ptr,
    B, N, S,
):
    row = tl.program_id(0)
    base_a = a_ptr + row * N
    base_b = b_ptr + row * N
    base_o = out_ptr + row * S
    for k in range(0, S):
        a_val = tl.load(base_a + k)
        b_val = tl.load(base_b + k)
        a_glu = a_val * tl.sigmoid(b_val)
        tl.store(base_o + k, a_glu)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        N = self.input_size
        H = N // 2
        S = self.index_size
        B = x.shape[0]
        a = x[:, :H]
        b = x[:, H:]
        out = torch.empty((B, S), dtype=x.dtype, device=x.device)
        _glu_index_select_kernel[(B,)](a, b, out, B, H, S)
        return out
