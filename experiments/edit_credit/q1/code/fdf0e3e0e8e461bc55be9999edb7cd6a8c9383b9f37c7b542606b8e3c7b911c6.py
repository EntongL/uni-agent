import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_isinf_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    INF = float('inf')
    res = (x == INF) | (x == -INF)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute squeezed shape: remove all size-1 dims
        sq_shape = tuple(d for d in x.shape if d != 1)
        if len(sq_shape) == 0:
            sq_shape = ()
        N = x.numel()
        out = torch.empty(sq_shape, dtype=torch.bool, device=x.device)
        # flat views
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _squeeze_isinf_kernel[grid](x_flat, out_flat, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
