import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, Out, N, BLOCK: tl.constexpr):
    # Elementwise GELU. Per-element values match F.gelu to float32 rounding.
    # The final reduction is done by torch.sum (identical path to the
    # reference) so the total matches the reference's float32 summation.
    sqrt2 = 1.4142135623730951
    offs = tl.arange(0, BLOCK)
    for start in range(0, N, BLOCK):
        idx = start + offs
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        xg = 0.5 * x * (1.0 + tl.erf(x / sqrt2))
        tl.store(Out + idx, xg, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1)
        N = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        out = torch.empty(N, device=x.device, dtype=x.dtype)
        _gelu_kernel[grid](x, out, N, BLOCK=BLOCK)
        return torch.sum(out)
