import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_dim0_kernel(x_ptr, out_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    col = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N
    x = tl.load(x_ptr + offs_m[:, None] * N + (col * BN + offs_n)[None, :],
                mask=m_mask[:, None] & n_mask[None, :], other=float('-inf'))
    mx = tl.max(x, axis=0)
    e = tl.exp(x - mx)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(out_ptr + offs_m[:, None] * N + (col * BN + offs_n)[None, :], y,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _count_nonzero_rows_kernel(x_ptr, out_ptr, N, BN: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BN)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    nz = tl.sum(tl.where(x != 0.0, 1, 0).to(tl.int32), axis=0)
    tl.store(out_ptr + row, nz)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        M, N = x.shape
        sm = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        grid = (N // BN,)
        _softmax_dim0_kernel[grid](x, sm, M, N, BM=BM, BN=BN)
        out = torch.empty((M,), device=x.device, dtype=torch.int64)
        _count_nonzero_rows_kernel[(M,)](sm, out, N, BN=triton.next_power_of_2(N))
        return out
