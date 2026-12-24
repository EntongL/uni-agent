import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(X, Out, DIAG, M, N,
                           BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs)

    # triu: keep where col - row >= DIAG
    mask = (offs_n[None, :] - offs_m[:, None]) >= DIAG
    x = tl.where(mask, x, 0.0)

    # torch.remainder(x,3) -> fmod(x,3) + (fmod(x,3)<0)*3
    # fmod(x,3) = x - floor(x/3)*3 ; scalar divide keeps fp precision exact
    q = tl.floor(x / 3.0)
    f = x - q * 3.0
    r = tl.where(f < 0, f + 3.0, f)

    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], r)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _triu_remainder_kernel[grid](
            x, out, self.diagonal, M, N, BM=BM, BN=BN,
        )
        return out
