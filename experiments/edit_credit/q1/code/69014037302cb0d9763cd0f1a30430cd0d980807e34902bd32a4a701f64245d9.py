import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, M, N, BLOCK: tl.constexpr):
    # X shape: [P, M, N] (P = product of dims before the reduced dim)
    # Reduce along M (axis 1), output [P, N]
    p = tl.program_id(0)
    n = tl.program_id(1)
    best = tl.full([1], float('inf'), dtype=tl.float32)
    for m in range(0, M):
        v = tl.load(X + (p * M + m) * N + n)
        best = tl.minimum(best, v)
    tl.store(Out + p * N + n, best * best)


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
        _min_mul_kernel[grid](x, out, m, n, BLOCK=32)
        return out
