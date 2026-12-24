import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_kernel(X, Out, scalar,
                      N, F, D1, D2,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    f = tl.program_id(1)
    # row-major contiguous tensor shape [N, F, D1, D2]
    # element (n, f, i, j) -> n*(F*D1*D2) + f*(D1*D2) + i*D2 + j
    base = row * (F * D1 * D2) + f * (D1 * D2)
    inner = D1 * D2
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, inner, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < inner
        v = tl.load(X + base + offs, mask=mask, other=0.0)
        acc += v
    m = tl.sum(acc, 0) / inner
    m = m * scalar
    out_off = row * F + f
    tl.store(Out + out_off, m)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.scalar_tensor = torch.scalar_tensor(1.0)

    def forward(self, x):
        N, F, D1, D2 = x.shape
        out = torch.empty((N, F, 1), device=x.device, dtype=torch.float32)
        scalar = float(self.scalar_tensor)
        BLOCK_SIZE = 1024
        _mean_dim1_kernel[(N, F)](
            x, out, scalar,
            N, F, D1, D2,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
