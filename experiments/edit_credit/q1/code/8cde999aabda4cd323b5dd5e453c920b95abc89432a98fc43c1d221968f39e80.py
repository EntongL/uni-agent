import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Out,
                     M, N,
                     BD: tl.constexpr):
    m = tl.program_id(0)
    d0 = tl.program_id(1)

    base = X + m * N
    offs_d = d0 * BD + tl.arange(0, BD)
    acc = tl.full([BD], float("-inf"), dtype=tl.float32)
    for n in range(0, N):
        vals = tl.load(base + n * N + offs_d)
        acc = tl.maximum(acc, vals)
    out = tl.log2(acc)
    tl.store(Out + m * N + offs_d, out)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N, *rest = x.shape
        Nprod = 1
        for r in rest:
            Nprod *= r
        out = torch.empty((M,) + (1,) * (x.dim() - 2) + (Nprod,), dtype=x.dtype, device=x.device)
        BD = 64
        grid = (M, Nprod // BD)
        _max_log2_kernel[grid](x, out, M, Nprod, BD=BD)
        return out
