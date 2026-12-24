import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_kernel(X, Out, scalar_ptr,
                      N, F, M,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    f = tl.program_id(1)
    # row-major contiguous tensor shape [N, F, M, M]
    # element (n, f, i, j) -> n*(F*M*M) + f*(M*M) + i*M + j
    base = row * (F * M * M) + f * (M * M)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, M * M, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < M * M
        v = tl.load(X + base + offs, mask=mask, other=0.0)
        acc += v
    m = acc / (M * M)
    m = m * tl.load(scalar_ptr)
    out_off = row * F + f
    tl.store(Out + out_off, tl.sum(m, 0))


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.scalar_tensor = torch.scalar_tensor(1.0)

    def forward(self, x):
        N, F, M, K = x.shape
        assert F == K
        out = torch.empty((N, F, 1), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 1024
        _mean_dim1_kernel[(N, F)](
            x, out, self.scalar_tensor,
            N, F, M,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
