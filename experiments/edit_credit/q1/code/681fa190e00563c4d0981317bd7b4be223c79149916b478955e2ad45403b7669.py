import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _clamp_softplus_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # torch.maximum(x, zeros_like(x)) then nn.Softplus(x): log(1 + exp(max(x,0)))
    xm = tl.maximum(x, 0.0)
    y = tl.log(1.0 + tl.exp(xm))
    tl.store(y_ptr + offs, y, mask=mask)


def _softplus_clamp(x: torch.Tensor) -> torch.Tensor:
    """Triton: out = log(1 + exp(max(x, 0))) on a flattened contiguous tensor."""
    if x.is_cuda:
        dev = x.device
    else:
        dev = x.device
    flat = x.contiguous()
    N = flat.numel()
    y = torch.empty_like(flat)
    if N == 0:
        return y.view_as(x)
    BLOCK_SIZE = 256
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    _clamp_softplus_kernel[grid](flat, y, N, BLOCK_SIZE=BLOCK_SIZE)
    return y.view_as(x)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = self.linear1(x)
        x = _softplus_clamp(x)
        return x
