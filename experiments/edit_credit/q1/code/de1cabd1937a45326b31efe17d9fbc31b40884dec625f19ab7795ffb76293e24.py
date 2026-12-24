import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_kernel(X, OUT, N, M):
    pid = tl.program_id(0)  # column index
    acc = 0.0
    for r in range(0, N):
        x = tl.load(X + r * M + pid)
        c = tl.cos(x)
        acc += c
        tl.store(OUT + r * M + pid, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        M = 1
        for d in x.shape[1:]:
            M *= d
        out = torch.empty_like(x)
        grid = (M,)
        _cos_cumsum_kernel[grid](x, out, N, M)
        return out
