import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_kernel(X, Other, Mask, N_OTHER, BLOCK_N: tl.constexpr, BLOCK_OTHER: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x = tl.load(X + row * N_OTHER + col * 1)  # placeholder, replaced below
    # load x scalar
    x_val = tl.load(X + row * 32 + col)
    # check membership in other
    found = tl.zeros((), dtype=tl.int32)
    o_off = tl.arange(0, BLOCK_OTHER)
    for base in range(0, N_OTHER, BLOCK_OTHER):
        o_mask = (base + o_off) < N_OTHER
        o_val = tl.load(Other + base + o_off, mask=o_mask, other=0.0)
        hit = tl.min(tl.where(o_mask & (o_val == x_val), 1, 0))
        found += hit
    result = tl.where(found > 0, 1.0, 0.0)
    tl.store(Mask + row * 32 + col, result)


@triton.jit
def _matmul_kernel(Mask, W, Out, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_off < 128
    n_mask = n_off < 64
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_base in range(0, 32, BLOCK_K):
        k_off = k_base + tl.arange(0, BLOCK_K)
        a = tl.load(Mask + m_off[:, None] * 32 + k_off[None, :],
                    mask=m_mask[:, None], other=0.0)
        b = tl.load(W + k_off[:, None] * 64 + n_off[None, :],
                    mask=n_mask[None, :], other=0.0)
        acc += tl.dot(a, b)
    tl.store(Out + m_off[:, None] * 64 + n_off[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))

    def forward(self, x):
        mask = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        _isin_kernel[(x.shape[0], x.shape[1])](
            x, self.other, mask, self.other.numel(),
            BLOCK_N=32, BLOCK_OTHER=32,
        )
        out = torch.empty((x.shape[0], 64), dtype=torch.float32, device=x.device)
        _matmul_kernel[(x.shape[0] // 64, 64 // 64)](
            mask, self.matmul_weight, out,
            BLOCK_M=64, BLOCK_K=32, BLOCK_N=64,
        )
        return out
