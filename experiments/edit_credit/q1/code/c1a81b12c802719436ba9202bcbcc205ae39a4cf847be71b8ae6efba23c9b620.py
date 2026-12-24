import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_maximum_kernel(X_ptr, Y_ptr, Out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X_ptr + offs, mask=mask)
    y = tl.load(Y_ptr + offs, mask=mask)
    y_sig = tl.sigmoid(y)
    res = tl.maximum(x, y_sig)
    tl.store(Out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sigmoid_maximum_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
