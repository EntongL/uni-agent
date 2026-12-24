import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elu(x):
    # ELU: x if x > 0 else expm1(x)  (alpha=1, scale=1)
    return tl.where(x > 0, x, tl.exp(x) - 1.0)


@triton.jit
def _topk_elu_kernel(X, OUT, k, D, ROWS, BLOCK_D: tl.constexpr):
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    xb = tl.load(X + r * D + offs, mask=mask, other=float("-inf"))
    for i in tl.range(0, k):
        idx = tl.argmax(xb, axis=0)
        val = tl.max(xb, axis=0)
        eluv = _elu(val)
        tl.store(OUT + r * D + i, eluv)
        xb = tl.where(offs == idx, float("-inf"), xb)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        k = self.k
        if x.dim() == 1:
            D = x.numel()
            ROWS = 1
            flat = x
        else:
            D = x.shape[-1]
            ROWS = x.numel() // D
            flat = x.view(-1, D)
        out = torch.empty_like(flat)
        BLOCK_D = triton.next_power_of_2(D)
        _topk_elu_kernel[(ROWS,)](flat, out, k, D, ROWS, BLOCK_D=BLOCK_D)
        return out.view_as(x)
