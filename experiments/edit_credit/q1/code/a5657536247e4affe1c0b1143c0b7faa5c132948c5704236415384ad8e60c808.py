import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _rep_tan_kernel(X, Out, M, N, RINV, DIM,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M
    rn = pid_n * BLOCK_N
    offs_m = rm + tl.arange(0, BLOCK_M)
    offs_n = rn + tl.arange(0, BLOCK_N)
    if DIM == 0:
        # out[i, j] = tan(x[i*RINV, j])
        src_m = offs_m * RINV
        mask = (offs_m < M) & (offs_n < N)
        v = tl.load(X + src_m[:, None] * N + offs_n[None, :], mask=mask)
        v = tl.tan(v)
        tl.store(Out + offs_m[:, None] * N + offs_n[None, :], v, mask=mask)
    else:
        # out[i, j] = tan(x[i, j*RINV])
        src_n = offs_n * RINV
        mask = (offs_m < M) & (offs_n < N)
        v = tl.load(X + offs_m[:, None] * N + src_n[None, :], mask=mask)
        v = tl.tan(v)
        tl.store(Out + offs_m[:, None] * N + offs_n[None, :], v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        R = self.repeat_interleave_values
        DIM = self.repeat_interleave_dim
        M, N = x.shape
        OM, ON = (M * R, N) if DIM == 0 else (M, N * R)
        out = torch.empty((OM, ON), dtype=x.dtype, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = ((OM + BLOCK_M - 1) // BLOCK_M, (ON + BLOCK_N - 1) // BLOCK_N)
        _rep_tan_kernel[grid](x, out, M, N, 1.0 / R, DIM,
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    x = torch.tensor([1, 2, 3], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [3, 0]
