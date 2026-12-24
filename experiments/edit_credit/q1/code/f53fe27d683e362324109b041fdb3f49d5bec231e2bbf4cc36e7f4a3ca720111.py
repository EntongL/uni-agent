import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_topk_elu_kernel(X, OUT, W, k, R, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < W
    base = X + row * W
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    NEG = float("-inf")
    obase = OUT + row * k
    for i in tl.range(k, num_stages=1):
        m = tl.max(x)
        ev = tl.where(m >= 0.0, m, tl.exp(m) - 1.0)
        tl.store(obase + i, ev)
        x = tl.where(x == m, NEG, x)


class ModelNew(nn.Module):
    def __init__(self, k: int = 128):
        super().__init__()
        self.k = int(k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.contiguous().to(torch.float32)
        shape = x2.shape
        W = int(shape[-1])
        R = int(x2.numel() // W)
        kk = self.k
        if kk > W:
            kk = W
        xflat = x2.reshape(R, W)
        out = torch.empty((R, kk), device=x2.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(W)
        _row_topk_elu_kernel[(R,)](xflat, out, W, kk, R, BLOCK=BLOCK, num_stages=1)
        return out
