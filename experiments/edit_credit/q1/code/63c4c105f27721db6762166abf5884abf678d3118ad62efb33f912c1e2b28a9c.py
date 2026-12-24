import torch
import triton
import triton.language as tl


@triton.jit
def _eq_log10_kernel(X, Y, Out, N, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    eq = (x == y).to(tl.float32)
    val = tl.log(eq + eps) / tl.log(10.0)
    tl.store(Out + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _eq_log10_kernel[grid](x, y, out, N, self.eps, BLOCK_SIZE=BLOCK_SIZE)
        return out
