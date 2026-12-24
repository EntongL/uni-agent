import torch
import triton
import triton.language as tl


@triton.jit
def _log_expm1_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # expm1(log(x)) == exp(log(x) - 1) + 1 == x - 1 (exact identity)
    y = x - 1.0
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _log_expm1_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
