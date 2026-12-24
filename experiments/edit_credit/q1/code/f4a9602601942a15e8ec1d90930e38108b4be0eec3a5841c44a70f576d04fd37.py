import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_dim1_kernel(X, OUT, N, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * (N * K)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for k0 in range(0, K, BLOCK_SIZE):
        k = k0 + tl.arange(0, BLOCK_SIZE)
        mask = k < K
        vals = tl.load(X + base + k, mask=mask, other=0.0)
        e = tl.erf(vals)
        nz = (e != 0.0).to(tl.int32)
        acc = tl.where(mask, nz, 0)
    res = tl.max(acc, 0)
    tl.store(OUT + row, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, K = x.shape
        x = x.contiguous()
        out = torch.empty((B,), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 128
        _erf_any_dim1_kernel[(B,)](x, out, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
