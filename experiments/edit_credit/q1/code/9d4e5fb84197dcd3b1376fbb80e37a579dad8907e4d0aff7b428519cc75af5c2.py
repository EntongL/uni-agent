import torch
import triton
import triton.language as tl


@triton.jit
def _tril_flip_kernel(x_ptr, out_ptr, N):
    # Each program handles one element (i, j) of the N x N output
    pid = tl.program_id(0)
    i = pid // N
    j = pid % N
    # output[i,j] = x[N-1-i, N-1-j] if j >= i, else 0
    src_i = N - 1 - i
    src_j = N - 1 - j
    if j >= i:
        val = tl.load(x_ptr + src_i * N + src_j)
    else:
        val = 0.0
    tl.store(out_ptr + i * N + j, val)


class ModelNew(torch.nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]
        out = torch.empty_like(x)
        _tril_flip_kernel[(N * N,)](x, out, N)
        return out
