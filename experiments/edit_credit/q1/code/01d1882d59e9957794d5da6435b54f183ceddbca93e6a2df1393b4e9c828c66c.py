import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_isneginf_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    x32 = x.to(tl.float32)
    # isneginf(silu(x)): silu(-inf)=-inf -> True ; silu(+inf)=+inf, silu(finite)=finite -> False
    # for every real input this reduces to (x == -inf).
    out = (x32 == float("-inf")).to(tl.int8)
    tl.store(OUT + offs, out, mask=mask)


def _grid_meta(N, BLOCK_SIZE):
    return ((N + BLOCK_SIZE - 1) // BLOCK_SIZE,), {}


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        BLOCK_SIZE = 1024
        grid, meta = _grid_meta(N, BLOCK_SIZE)
        out_i8 = torch.empty((N,), device=x.device, dtype=torch.int8)
        _silu_isneginf_kernel[grid](x, out_i8, N, BLOCK_SIZE=BLOCK_SIZE, **meta)
        out = out_i8.view(torch.bool)
        return out.view(x.shape)
