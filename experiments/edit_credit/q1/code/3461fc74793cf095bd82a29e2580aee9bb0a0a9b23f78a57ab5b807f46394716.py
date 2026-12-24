import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_dim1_kernel(X, OUT, N, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    k = tl.program_id(1)
    base = row * (N * K) + k
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for n0 in range(0, N, BLOCK_SIZE):
        n = n0 + tl.arange(0, BLOCK_SIZE)
        mask = n < N
        vals = tl.load(X + base + n * K, mask=mask, other=0.0)
        e = tl.erf(vals)
        nz = (e != 0.0).to(tl.int32)
        acc = tl.where(mask, nz, 0)
    res = tl.max(acc, 0)
    tl.store(OUT + row * K + k, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, K = x.shape
        x = x.contiguous()
        out = torch.empty((B, K), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 128
        _erf_any_dim1_kernel[(B, K)](x, out, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
