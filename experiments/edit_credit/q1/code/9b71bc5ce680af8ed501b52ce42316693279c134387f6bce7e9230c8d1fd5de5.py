import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_elu_kernel(X, OUT, N, k, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("-inf"))
    NEG = float("-inf")
    for i in range(k):
        m = tl.max(x)
        v = m
        ev = tl.where(v >= 0.0, v, tl.exp(v) - 1.0)
        tl.store(OUT + i, ev)
        ismax = (x == m) & (offs < N)
        sel = tl.where(ismax, offs, BLOCK)
        idx = tl.min(sel)
        x = tl.where(offs == idx, NEG, x)


class ModelNew(nn.Module):
    def __init__(self, k: int = 128):
        super().__init__()
        self.k = int(k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.contiguous().to(torch.float32)
        N = x2.numel()
        k = self.k
        if k > N:
            k = N
        out = torch.empty((k,), device=x2.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(max(1, N))
        _topk_elu_kernel[(1,)](x2, out, N, k, BLOCK=BLOCK)
        return out
