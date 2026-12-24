import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    inf = tl.abs(x) == float("inf")
    tl.store(OUT + offs, inf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reference: torch.isinf(torch.detach(x)). detach is an identity view
        # (no-op for isinf, gradient-adjacency only); values are bit-identical.
        out = torch.empty_like(x, dtype=torch.bool)
        N = x.numel()
        if N == 0:
            return out
        xf = x.reshape(-1)
        of = out.reshape(-1)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_kernel[grid](xf, of, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.tensor([float("inf"), 1.0, float("inf")])
    return [x]


def get_init_inputs():
    return []
