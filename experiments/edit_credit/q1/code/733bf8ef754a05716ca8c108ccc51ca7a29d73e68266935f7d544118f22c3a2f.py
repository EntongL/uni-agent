import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr,
                           M, N, diagonal,
                           BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # row index i, col index j
    keep = (offs_n - offs_m[:, None]) >= diagonal

    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :])
    res = tl.where(keep, x, 0.0)

    # C++ fmod (torch.remainder) via integer division:
    # q = floor(|x| / 3), r = |x| - q*3, sign of x
    ax = tl.abs(res)
    q = (ax // 3.0).to(tl.int32)
    r = ax - q.to(tl.float32) * 3.0
    res = tl.where(res < 0, -r, r)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], res)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 32
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _triu_remainder_kernel[grid](x, out, M, N, self.diagonal,
                                     BLOCK_SIZE=BLOCK_SIZE)
        return out
