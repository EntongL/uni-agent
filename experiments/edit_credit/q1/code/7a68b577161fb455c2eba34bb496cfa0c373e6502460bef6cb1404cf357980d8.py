import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_tile_kernel(X, OUT, BLK: tl.constexpr):
    x = tl.load(X + tl.arange(0, BLK))
    v = tl.abs(x) + 1.0
    r = v == float("inf")
    tl.store(OUT + tl.arange(0, BLK), tl.sum(r.to(tl.float32), 0) > 0.0)


@triton.jit
def _isinf_tail_kernel(X, OUT, N, BLK: tl.constexpr):
    offs = (N - BLK) + tl.arange(0, BLK)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=0.0)
    v = tl.abs(x) + 1.0
    r = tl.sum((v == float("inf")).to(tl.float32), 0) > 0.0
    tl.store(OUT + offs, r, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        out = torch.empty_like(x, dtype=torch.bool)
        N = x.numel()
        BLK = 256
        nfull = N // BLK
        if nfull > 0:
            _isinf_tile_kernel[(nfull,)](x.reshape(-1), out.reshape(-1), BLK=BLK)
        if N % BLK != 0:
            _isinf_tail_kernel[(1,)](x.reshape(-1), out.reshape(-1), N, BLK=BLK)
        return out
