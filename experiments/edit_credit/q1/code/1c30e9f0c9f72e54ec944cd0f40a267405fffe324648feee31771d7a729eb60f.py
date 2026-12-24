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
    for i in tl.range(k, num_stages=1):
        m = tl.max(x)
        ev = tl.where(m >= 0.0, m, tl.exp(m) - 1.0)
        tl.store(OUT + i, ev)
        x = tl.where(x == m, NEG, x)


class ModelNew(nn.Module):
    def __init__(self, k: int = 128):
        super().__init__()
        self.k = int(k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.contiguous().to(torch.float32)
        N = x2.numel()
        kk = self.k
        if kk > N:
            kk = N
        out = torch.empty((N,), device=x2.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(N)
        _topk_elu_kernel[(1,)](x2, out, N, N, BLOCK=BLOCK, num_stages=1)
        return out
