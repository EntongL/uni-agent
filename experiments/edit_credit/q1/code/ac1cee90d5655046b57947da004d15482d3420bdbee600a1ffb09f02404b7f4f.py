import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elu(x):
    # ELU: x if x > 0 else expm1(x)  (alpha=1, scale=1)
    return tl.where(x > 0, x, tl.exp(x) - 1.0)


@triton.jit
def _topk_elu_kernel(X, OUT, k, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xb = tl.load(X + offs, mask=mask, other=float("-inf"))
    for i in tl.range(0, k):
        idx = tl.argmax(xb, axis=0)
        val = tl.max(xb, axis=0)
        eluv = _elu(val)
        tl.store(OUT + i, eluv)
        xb = tl.where(offs == idx, float("-inf"), xb)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        k = self.k
        out = torch.empty((k,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _topk_elu_kernel[(1,)](x, out, k, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
