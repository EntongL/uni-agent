import torch
import triton
import triton.language as tl


@triton.jit
def _log_expm1_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # expm1(log(x)) computed accurately via Taylor for small |log(x)|
    logx = tl.log(x)
    # Horner / Taylor: e^t - 1 = t + t^2/2 + t^3/6 + t^4/24 + t^5/120 + t^6/720
    t = logx
    y = t * (1.0 + t * (0.5 + t * (1.0 / 6.0 + t * (1.0 / 24.0 + t * (1.0 / 120.0 + t * (1.0 / 720.0 + t * (1.0 / 5040.0)))))))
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
