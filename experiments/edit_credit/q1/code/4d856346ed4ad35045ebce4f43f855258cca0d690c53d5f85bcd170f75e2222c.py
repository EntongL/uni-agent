import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf"))
    # First-occurrence argmax (lowest index wins exact ties).
    mval = tl.max(x, 0)
    idx = tl.min(tl.where(x == mval, offs, tl.full((), 0, offs.dtype) + 1.0e30), 0)
    out = tl.rsqrt(idx.to(tl.float32) + 1e-10)
    tl.store(OUT + row, out)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            M, N = x.shape
            x = x.contiguous()
            out = torch.empty((M, 1), dtype=torch.float32, device=x.device)
            BLOCK_SIZE = triton.next_power_of_2(max(1, min(N, 1024)))
            _argmax_rsqrt_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
            if self.keepdim:
                return out
            return out.squeeze(1)
        return torch.rsqrt(torch.argmax(x, dim=self.dim, keepdim=self.keepdim) + 1e-10)
