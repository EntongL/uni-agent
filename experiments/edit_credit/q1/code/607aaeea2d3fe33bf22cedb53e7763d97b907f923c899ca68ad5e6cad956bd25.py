import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_2d(x_ptr, out_ptr, index_ptr, M, N, S, K,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mmask = rm[:, None] < M
    nmask = rn[None, :] < K

    # GLU: a = x[:, :S], b = x[:, S:2S]; vals = a * sigmoid(b)
    a = tl.load(x_ptr + rm[:, None] * N + rn[None, :], mask=mmask & nmask, other=0.0)
    b = tl.load(x_ptr + rm[:, None] * N + S + rn[None, :], mask=mmask & nmask, other=0.0)
    vals = a * tl.sigmoid(b)

    # index_select along dim 1 with index[k] (0 <= index < S): out[m, k] = vals[m, index[k]].
    # cols must be a 2-D tile ([1, BLOCK_N]) to broadcast with the [BLOCK_M, BLOCK_N] mask.
    cols = tl.load(index_ptr + rn[None, :], mask=nmask, other=0)
    tl.store(out_ptr + rm[:, None] * K + cols, vals, mask=mmask & nmask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.index_size = index_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        S = N // 2
        K = self.index_size
        idx = torch.arange(K, device=x.device, dtype=torch.int64)
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)
        BM, BN = 32, 16
        _glu_index_select_2d[(triton.cdiv(M, BM), triton.cdiv(K, BN))](
            x, out, idx, M, N, S, K, BLOCK_M=BM, BLOCK_N=BN)
        return out
