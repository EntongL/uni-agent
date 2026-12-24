import torch
import triton
import triton.language as tl


@triton.jit
def _log_flip_kernel(X, Out, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for tile in range(pid, M * N, tl.num_programs(0)):
        i = tile // N
        j = tile % N
        # flipped source indices: out[i, j] = log(x[M-1-i, N-1-j])
        si = M - 1 - i
        sj = N - 1 - j
        src = si * N + sj
        val = tl.load(X + src)
        val = tl.log(val)
        tl.store(Out + tile, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        M = x.shape[0]
        N = x.shape[1]
        grid = (256,)
        _log_flip_kernel[grid](x, out, M, N, BLOCK=1)
        return out
