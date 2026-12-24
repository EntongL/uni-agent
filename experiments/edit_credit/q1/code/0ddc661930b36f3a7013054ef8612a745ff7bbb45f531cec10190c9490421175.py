import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(
    a_ptr, b_ptr, out_ptr,
    B, N, M, S,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    a_val = tl.load(a_ptr + rm[:, None] * N + rn[None, :])
    b_val = tl.load(b_ptr + rm[:, None] * N + rn[None, :])
    a_glu = a_val * tl.sigmoid(b_val)

    idx = S * tl.arange(0, BLOCK_N)
    tl.store(out_ptr + rm[:, None] * S + idx[None, :], a_glu)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.index = torch.arange(index_size)

    def forward(self, x):
        N = self.input_size
        H = N // 2
        S = self.index_size
        B = x.shape[0]
        a = x[:, :H]
        b = x[:, H:]
        out = torch.empty((B, S), dtype=x.dtype, device=x.device)
        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(B, BLOCK_M), triton.cdiv(S, BLOCK_N))
        _glu_index_select_kernel[grid](a, b, out, B, H, S, H, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
