import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # X shape: [P, M, N] (P = product of dims before the reduced dim).
    # Reference computes torch.min(x, dim=1)[0] then squares it -> output [P, N].
    # Each program handles output column n and reduces over the M axis.
    p = tl.program_id(0)
    n = tl.program_id(1)
    base = X + p * M * N
    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    best = tl.full([BLOCK_N], 0.0, dtype=tl.float32)
    m_start = 0
    while m_start < M:
        m_off = tl.arange(0, BLOCK_M)
        m_mask = (m_start + m_off) < M
        row_mask = m_mask[:, None]
        col_mask = n_mask[None, :]
        addr = base + (m_start + m_off)[:, None] * N + n_offs[None, :]
        x = tl.load(addr, mask=row_mask & col_mask, other=0.0)
        best = tl.minimum(best, tl.min(x, axis=0))
        m_start += BLOCK_M
    tl.store(Out + p * N + n_offs, best * best, mask=n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        p = shape[0]
        m = shape[1]
        n = shape[-1]
        out = torch.empty(shape[:1] + shape[2:], dtype=x.dtype, device=x.device)
        grid = (p, n)
        _min_mul_kernel[grid](x, out, m, n, BLOCK_M=32, BLOCK_N=16)
        return out
