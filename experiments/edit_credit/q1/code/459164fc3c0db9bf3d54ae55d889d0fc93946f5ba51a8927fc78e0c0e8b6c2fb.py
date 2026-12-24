import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_isnan_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    result = tl.exp(x)
    out = (result != result)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _exp_isnan_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
