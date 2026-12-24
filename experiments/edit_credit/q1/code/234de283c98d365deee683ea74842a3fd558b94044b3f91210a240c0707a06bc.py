import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_isinf_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # inf is the only non-NaN value whose square equals +inf:
    # finite -> finite square, NaN -> NaN square, +/-inf -> inf square.
    sq = x * x
    inf = (sq == sq) & (sq == float("inf"))
    tl.store(Out + offs, inf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        out = torch.empty(N, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _flatten_isinf_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        # Match nn.Flatten() shape: (batch, prod(rest)).
        if x.dim() >= 2:
            out = out.view(x.shape[0], -1)
        return out
