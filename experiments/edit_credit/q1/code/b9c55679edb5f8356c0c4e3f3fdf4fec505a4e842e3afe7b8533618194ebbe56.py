import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, Y, N, EPS, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    mx = tl.max(x, 0)
    idx = tl.argmax(x, 0)
    out = 1.0 / tl.sqrt(idx.to(tl.float32) + EPS)
    tl.store(Y + row, out)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if x.dim() == 1:
            N = x.numel()
            M = 1
        else:
            M = x.shape[0]
            N = x.shape[1]
        BLOCK_SIZE = triton.next_power_of_2(N)
        y = torch.empty((M, 1), dtype=torch.float32, device=x.device)
        _argmax_rsqrt_kernel[(M,)](x, y, N, 1e-10, BLOCK_SIZE=BLOCK_SIZE)
        if self.keepdim and x.dim() == 1:
            return y.view(1, 1)
        return y
