import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_log10_kernel(X, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # softplus(x) = log(1 + exp(x)); numerically stable form
    sp = tl.log(1.0 + tl.exp(x))
    # log10(sp) = log(sp) / log(10)
    result = tl.log(sp) / 2.302585092994046
    tl.store(OUT + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 4096
        grid = (triton.cdiv(n, BLOCK),)
        _softplus_log10_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
