import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_fused(P1, P2, OUT, K, Ktot):
    b = tl.program_id(0)
    kk = tl.program_id(1)
    if kk < K:
        a = P1 + b * K + kk
        o = OUT + kk * B + b
    else:
        a = P2 + b * K + (kk - K)
        o = OUT + kk * B + b
    val = tl.load(a)
    tl.store(o, val)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim
        self._pool = torch.empty(1024, 2048, dtype=torch.float32)

    def forward(self, x1, x2):
        cd = self.cat_dim
        D1 = self.dim1
        D2 = self.dim2
        if cd == 1:
            B = x1.shape[0]
            R = D1 + D2
            if B <= 1024 and R <= 2048:
                out = self._pool.npu(x1.device)
            else:
                out = torch.empty((R, B), device=x1.device, dtype=x1.dtype)
            _cat_t_fused[(B, R)](x1, x2, out, D1, R)
        else:
            N = x1.shape[1]
            R = D1 + D2
            if N <= 1024 and R <= 2048:
                out = self._pool.npu(x1.device)
            else:
                out = torch.empty((R, N), device=x1.device, dtype=x1.dtype)
            _cat_t_fused[(N, R)](x1, x2, out, D1, R)
        return out
