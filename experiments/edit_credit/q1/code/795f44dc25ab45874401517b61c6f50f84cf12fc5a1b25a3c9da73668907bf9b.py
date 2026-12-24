import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, M, N, BLOCK_M: tl.constexpr):
    # X shape: [P, M, N] (P = product of dims before the reduced dim)
    # Reduce along M (axis 1), output [P, N]
    p = tl.program_id(0)
    n = tl.program_id(1)
    base = X + p * M * N + n
    best = tl.full([BLOCK_M], float('inf'), dtype=tl.float32)
    m_start = 0
    while m_start < M:
        m_off = tl.arange(0, BLOCK_M)
        m_mask = (m_start + m_off) < M
        x = tl.load(base + (m_start + m_off) * N, mask=m_mask, other=float('inf'))
        best = tl.minimum(best, x)
        m_start += BLOCK_M
    val = tl.min(best, axis=0)
    tl.store(Out + p * N + n, val * val)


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
        _min_mul_kernel[grid](x, out, m, n, BLOCK_M=16)
        return out
