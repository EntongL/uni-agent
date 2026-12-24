import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_softplus_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.log(1.0 + tl.exp(x))
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape[0], x.shape[1] * x.shape[2] * x.shape[3],
                          dtype=x.dtype, device=x.device)
        n = out.numel()
        grid = (triton.cdiv(n, 4096),)
        _flatten_softplus_kernel[grid](x, out, n, BLOCK=4096)
        return out
