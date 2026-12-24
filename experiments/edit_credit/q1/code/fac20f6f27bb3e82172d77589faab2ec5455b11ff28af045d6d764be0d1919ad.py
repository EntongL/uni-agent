import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, N, BLOCK_M: tl.constexpr):
    # X shape: [P, M, N] with M == BLOCK_M (fits in one tile).
    # Reference computes torch.min(x, dim=1)[0] then squares it -> output [P, N].
    # Each program handles output column n and reduces the full M axis at once.
    p = tl.program_id(0)
    n = tl.program_id(1)
    m_off = tl.arange(0, BLOCK_M)
    x = tl.load(X + (p * BLOCK_M + m_off) * N + n)
    val = tl.min(x, axis=0)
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
        _min_mul_kernel[grid](x, out, n, BLOCK_M=m)
        return out
