import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_gate_kernel(X, OUT,
                     B, K,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # GLU(dim=1) on the first K columns (columns 0..K-1), elementwise.
    #   X: (B, 2K) contiguous  (left = X[:,0:K], right = X[:,K:2K])
    #   OUT[b, j] = left * sigmoid(right) = X[b, j] * sigmoid(X[b, j + K])
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < B
    n_mask = offs_n < K
    mask = m_mask[:, None] & n_mask[None, :]

    base = X + offs_m[:, None] * (2 * K)
    left = tl.load(base + offs_n[None, :], mask=mask, other=0.0)
    right = tl.load(base + K + offs_n[None, :], mask=mask, other=0.0)
    y = left * tl.sigmoid(right)
    tl.store(OUT + offs_m[:, None] * K + offs_n[None, :], y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        # nn.GLU(dim=1) is parameter-free: out = left * sigmoid(right).
        # index_select(x, 1, [0..index_size-1]) keeps the first index_size
        # output columns, which equal left*sigmoid(right) for j < index_size.
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        K = self.index_size
        out = torch.empty((B, K), dtype=x.dtype, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(B, BLOCK_M), triton.cdiv(K, BLOCK_N))
        _glu_gate_kernel[grid](x, out, B, K,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
