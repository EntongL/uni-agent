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
    res = tl.abs(x) == float("inf")
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            out_shape = (x.numel(),)
        else:
            out_shape = (x.shape[0], x.numel() // x.shape[0])
        out = torch.empty(out_shape, dtype=torch.bool, device=x.device)
        x_flat = x.reshape(out_shape)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _flatten_isinf_kernel[grid](x_flat, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
