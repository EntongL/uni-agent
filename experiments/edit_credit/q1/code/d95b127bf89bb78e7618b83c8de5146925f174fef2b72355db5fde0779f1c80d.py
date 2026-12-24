import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr,
                       M, N,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # 1D grid over M (the dim-0 / reduction axis).
    m_start = tl.program_id(0) * BLOCK_M
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < N
    mask = m_mask[:, None] & n_mask[None, :]

    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0)
    x = tl.log(x)

    # Inclusive scan over dim 0 within the block:
    # inclusive[i] = exclusive_prefix[i] + x[i]
    # exclusive_prefix[i] = sum(x[0..i-1])
    total = tl.sum(x, axis=0)  # sum of all valid elements in the block
    excl = total - tl.cumsum(x, axis=0)  # exclusive prefix (valid at i<M)
    cum = excl + x  # inclusive

    optrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(optrs, cum, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        BLOCK_M = 32
        BLOCK_N = max(triton.next_power_of_2(N), 1)
        grid = (triton.cdiv(M, BLOCK_M),)

        _log_cumsum_kernel[grid](x, out, M, N,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
