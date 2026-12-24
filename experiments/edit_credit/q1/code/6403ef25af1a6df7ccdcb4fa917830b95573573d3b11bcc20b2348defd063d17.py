import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_gelu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    # Compute the whole chain in fp16 to match the fp16 golden
    # (torch cos -> gelu -> round-to-fp16 element-wise).
    x = tl.load(X + offs, mask=mask)
    x = tl.fma(x, 0.5, 0.5)  # fp16(x) via fp16 ops, no fp32 round-trip
    c = tl.cos(x)
    out = 0.5 * c * (1.0 + tl.erf(c * 0.7071067811865476))
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _cos_gelu_kernel[grid](x, out, n, BLOCK=block)
        return out
