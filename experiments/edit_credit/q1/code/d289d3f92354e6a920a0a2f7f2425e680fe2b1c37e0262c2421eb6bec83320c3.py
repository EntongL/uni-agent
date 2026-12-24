import torch
import triton
import triton.language as tl


@triton.jit
def _tril_flip_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is N x N. out[i][j] = x[N-1-j][N-1-i] if (N-1-j) >= (N-1-i) else 0
    # i.e. out[i][j] = x[N-1-j][N-1-i] if j <= i else 0
    i = tl.program_id(0)
    j = tl.program_id(1)
    src_i = N - 1 - j
    src_j = N - 1 - i
    if j <= i:
        val = tl.load(x_ptr + src_i * N + src_j)
    else:
        val = 0.0
    tl.store(out_ptr + i * N + j, val)


class ModelNew(torch.nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.shape[0]
        grid = (N, N)
        _tril_flip_kernel[grid](x, out, N, BLOCK=1)
        return out
