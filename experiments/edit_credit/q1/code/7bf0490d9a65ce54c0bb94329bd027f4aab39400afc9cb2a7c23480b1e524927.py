import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, out_ptr, index_ptr, M, N, S,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    a = tl.load(x_ptr + rm[:, None] * N + rn[None, :])
    b = tl.load(x_ptr + rm[:, None] * N + S + rn[None, :])

    gate = tl.sigmoid(b)
    vals = a * gate

    cols = tl.load(index_ptr + rn)

    out_ptrs = out_ptr + rm[:, None] * S + cols[None, :]
    tl.store(out_ptrs, vals)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        S = N // 2
        idx = self.index.contiguous()
        out = torch.empty((M, S), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(S, BLOCK_N))
        _glu_index_select_kernel[grid](x, out, idx, M, N, S,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
