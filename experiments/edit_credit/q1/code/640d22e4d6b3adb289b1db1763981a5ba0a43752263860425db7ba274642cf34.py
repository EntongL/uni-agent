import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_kernel(x_ptr, index_ptr, out_ptr,
                      M, N, K,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    idx = tl.load(index_ptr + offs_n)

    m_mask = offs_m < M
    n_mask = offs_n < K

    # GLU(x)[:, j] = sigmoid(x[:, j]) * x[:, j + N]
    base = offs_m[:, None] * (2 * N) + idx[None, :]
    a = tl.load(x_ptr + base + offs_m[:, None] * 0 + offs_n[None, :],
                mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    b = tl.load(x_ptr + base + N + offs_n[None, :],
                mask=m_mask[:, None] & n_mask[None, :], other=0.0)

    res = tl.sigmoid(a) * b

    out_offs = offs_m[:, None] * K + idx[None, :]
    tl.store(out_ptr + out_offs, res, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.input_size // 2
        K = self.index_size

        out = torch.empty((M, K), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_N))
        _glu_index_kernel[grid](x, self.index, out, M, N, K,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
