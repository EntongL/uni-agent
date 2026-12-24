import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Y, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    ybase = Y + row * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    # --- numerically stable softmax over the whole (contiguous) dim-1 row ---
    # m = max, e_i = exp(x_i - m), S = sum(e_i), softmax_i = e_i / S
    xrow = tl.load(base + offs, mask=mask, other=float('-inf'))
    m = tl.max(xrow)
    e = tl.exp(xrow - m)
    S = tl.sum(e)
    sm = e / S

    # reference: x = softmax(x); x = exp(x); return x
    out = tl.exp(sm)
    tl.store(ybase + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if x.dim() != 2:
            raise ValueError("expected 2D input")
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(max(N, 1))
        _softmax_exp_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
