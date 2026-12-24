import torch
import triton
import triton.language as tl


@triton.jit
def _tril_isneginf_kernel(X, OUT,
                          M, N,
                          BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    xv = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N), other=0.0)
    isneginf = tl.full((BLOCK_SIZE, BLOCK_SIZE), -float('inf'), tl.float32) == xv
    trilmask = offs_m[:, None] >= offs_n[None, :]
    valid = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    res = isneginf & trilmask & valid

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def _launch_tril_isneginf(x):
    M, N = x.shape
    out = torch.empty_like(x, dtype=torch.bool)
    BLOCK_SIZE = 16
    grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
    _tril_isneginf_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.empty(shape))

    def forward(self, x):
        return _launch_tril_isneginf(x)
