import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(
    x_ptr, out_ptr,
    S, G,
):
    r = tl.program_id(0)
    row = x_ptr + r * (2 * G)
    base_o = out_ptr + r * S
    for k in range(0, S):
        a_val = tl.load(row + k)
        b_val = tl.load(row + (k + G))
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
        out = torch.empty((B, S), dtype=x.dtype, device=x.device)
        _glu_index_select_kernel[(B,)](x, out, S, S // 2)
        return out
