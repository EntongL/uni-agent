import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(x_ptr, other_ptr, weight_ptr, out_ptr,
                         N, M, num_other,
                         BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr,
                         BLOCK_O: tl.constexpr):
    row = tl.program_id(0)
    n_off = tl.arange(0, BLOCK_N)
    n_mask = n_off < N
    x = tl.load(x_ptr + row * N + n_off, mask=n_mask, other=0.0)
    # isin: x matches any element of other
    o_off = tl.arange(0, BLOCK_O)
    o_mask = o_off < num_other
    other = tl.load(other_ptr + o_off, mask=o_mask, other=0.0)
    match = tl.max(tl.where((x[:, None] == other[None, :]) & o_mask[None, :], 1, 0), axis=1)
    m = match.to(tl.float32)
    # matmul: out = m @ weight  (weight is [N, M])
    m_off = tl.arange(0, BLOCK_M)
    m_mask = m_off < M
    w = tl.load(weight_ptr + m_off * N + n_off, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    # w is [M, N]; out = sum_n m[n] * w[:, n]
    out = tl.sum(m[None, :] * w, axis=1)
    tl.store(out_ptr + m_off, out, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))
        self.input_size = input_size
        self.other_size = other_size
        self.matmul_size = matmul_size

    def forward(self, x):
        out = torch.empty(x.shape[0], self.matmul_size[1], dtype=torch.float32, device=x.device)
        n = x.shape[1]
        m = self.matmul_size[1]
        grid = (x.shape[0],)
        _isin_matmul_kernel[grid](
            x, self.other, self.matmul_weight, out,
            n, m, self.other_size,
            BLOCK_N=triton.next_power_of_2(n),
            BLOCK_M=triton.next_power_of_2(m),
            BLOCK_O=triton.next_power_of_2(self.other_size),
        )
        return out
