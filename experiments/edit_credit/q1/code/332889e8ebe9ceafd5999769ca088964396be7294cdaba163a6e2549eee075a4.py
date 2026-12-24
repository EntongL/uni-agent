import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, N, R, C, BLOCK_N: tl.constexpr):
    # X: [M, N, R, C]; reduce min over dim 1 (N)
    # Out: [M, R, C]
    pid = tl.program_id(0)  # over M*R*C
    m_idx = pid // (R * C)
    rc = pid % (R * C)
    r = rc // C
    c = rc % C
    # element (m, n, r, c) is at ((m*N + n)*R + r)*C + c
    base = (m_idx * N * R + r) * C + c
    m = float('inf')
    for i in range(0, N, BLOCK_N):
        offs = i + tl.arange(0, BLOCK_N)
        mask = offs < N
        ptrs = base + offs * (R * C)
        vals = tl.load(X + ptrs, mask=mask, other=float('inf'))
        m = tl.minimum(m, tl.min(vals))
    tl.store(Out + pid, m * m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        m, n, r, c = x.shape
        out = torch.empty((m, r, c), device=x.device, dtype=torch.float32)
        grid = (m * r * c,)
        _min_mul_kernel[grid](x, out, n, r, c, BLOCK_N=32)
        return out
