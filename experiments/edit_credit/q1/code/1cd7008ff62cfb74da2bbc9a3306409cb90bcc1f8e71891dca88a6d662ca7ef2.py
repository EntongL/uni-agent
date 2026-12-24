import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model as _RefModel


@triton.jit
def _probe_kernel(X, IDX, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    idx = tl.load(IDX + offs_m)
    x = tl.load(X + offs_m[:, None] * N + idx[:, None] + offs_n[None, :])
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], x)


class ModelNew(_RefModel):
    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        p0 = self.param_dict["param_0"]
        M, N = x.shape

        xg = torch.empty_like(x)
        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _probe_kernel[grid](x, indices, xg, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        g = xg * p0
        return g
