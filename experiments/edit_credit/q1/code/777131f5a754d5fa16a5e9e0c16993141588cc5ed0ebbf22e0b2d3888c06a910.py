import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_expm1_kernel(Y, OUT, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    y = tl.load(Y + offs, mask=mask)
    # SiLU: y * sigmoid(y) = y / (1 + exp(-y))
    s = y / (1.0 + tl.exp(-y))
    # expm1(s) = exp(s) - 1
    res = tl.exp(s) - 1.0
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.linear.out_features
        y = F.linear(x, self.linear.weight, self.linear.bias)
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        n_elem = M * N
        BLOCK_SIZE = 1024
        _silu_expm1_kernel[(triton.cdiv(n_elem, BLOCK_SIZE),)](
            y, out, n_elem, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
