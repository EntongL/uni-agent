import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(X, Other, W, Out,
                        N_OTHER: tl.constexpr,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                        BLOCK_OTHER: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_off < 128
    n_mask = n_off < 64

    # Build the isin mask for the M tile: (BLOCK_M, 32)
    k_off = tl.arange(0, 32)
    x = tl.load(X + m_off[:, None] * 32 + k_off[None, :],
                mask=m_mask[:, None], other=0.0)
    # mask[m, k] = 1 if x[m,k] is in other
    isin = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
    for ob in range(0, N_OTHER, BLOCK_OTHER):
        o_off = ob + tl.arange(0, BLOCK_OTHER)
        o_val = tl.load(Other + o_off, mask=o_off < N_OTHER, other=0.0)
        # compare x (BLOCK_M,32) against each o_val scalar, accumulate
        for j in tl.static_range(BLOCK_OTHER):
            ov = tl.load(Other + ob + j)
            isin += tl.where(x == ov, 1.0, 0.0)
    isin = tl.where(isin > 0, 1.0, 0.0)

    # matmul: out = isin @ W  (BLOCK_M x 32) @ (32 x BLOCK_N)
    w = tl.load(W + k_off[:, None] * 64 + n_off[None, :],
                mask=n_mask[None, :], other=0.0)
    acc = tl.dot(isin, w)
    tl.store(Out + m_off[:, None] * 64 + n_off[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))

    def forward(self, x):
        out = torch.empty((x.shape[0], 64), dtype=torch.float32, device=x.device)
        _isin_matmul_kernel[(x.shape[0] // 64, 64 // 64)](
            x, self.other, self.matmul_weight, out,
            N_OTHER=self.other.numel(),
            BLOCK_M=64, BLOCK_N=64, BLOCK_OTHER=32,
        )
        return out
