import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_masked_fill_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    isneg = x == float('-inf')
    tl.store(Out + offs, isneg, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _isneginf_masked_fill_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
