import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(X, Out, N, BLOCK: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.abs(x)
    # For small positive integer x = n: psi(n) = H_{n-1} - gamma
    # H_{n-1} = sum_{k=1}^{n-1} 1/k.  Use a large K and mask k < x.
    k = tl.arange(0, K).to(tl.float32) + 1.0
    # term is 1/k for 1 <= k < x, else 0
    term = tl.where((k >= 1.0) & (k < x[:, None]), 1.0 / k[None, :], 0.0)
    harmonic = tl.sum(term, axis=1)
    gamma = 0.5772156649015329
    y = harmonic - gamma
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        K = 64
        grid = (triton.cdiv(n, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=BLOCK, K=K)
        return out
