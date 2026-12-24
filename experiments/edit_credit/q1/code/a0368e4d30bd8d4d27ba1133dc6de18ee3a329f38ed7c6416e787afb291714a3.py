import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_dim1_kernel(X, OUT, M, N, BR: tl.constexpr, BC: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BR + tl.arange(0, BR)
    rn = pid_n * BC + tl.arange(0, BC)
    xmask = (rm[:, None] < M) & (rn[None, :] < N)
    x = tl.load(X + rm[:, None] * N + rn[None, :], mask=xmask, other=0.0)
    x = tl.where(x != x, 0.0, x)
    s = tl.sum(x, 1)
    omask = (rm < M) & (pid_n == 0)
    tl.store(OUT + rm, s, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(new_shape)

    def forward(self, x):
        if len(self.new_shape) != 2 or self.new_shape[0] is None or self.new_shape[1] is None:
            x = torch.reshape(x, self.new_shape)
            return torch.nansum(x, dim=1)
        B, F = self.new_shape
        x = x.contiguous()
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        M, N = B, F
        BC = 256
        BR = 1
        grid = (triton.cdiv(M, BR), triton.cdiv(N, BC))
        _nansum_dim1_kernel[grid](x, out, M, N, BR=BR, BC=BC)
        return out
