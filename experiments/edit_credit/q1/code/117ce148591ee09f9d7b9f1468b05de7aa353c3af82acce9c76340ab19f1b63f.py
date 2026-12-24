import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, OUT, D, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(X + row * D + offs, mask=mask, other=float("-inf"))
    amax = tl.argmax(x, axis=0, tie_break_left=True)
    r = tl.rsqrt(amax.to(tl.float32) + 1e-10)
    tl.store(OUT + row, r)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R, D = x.shape[0], x.shape[1]
        out = torch.empty((R,), device=x.device, dtype=x.dtype)
        BLOCK_D = triton.next_power_of_2(D)
        _argmax_rsqrt_kernel[(R,)](x, out, D, BLOCK_D=BLOCK_D)
        if self.keepdim:
            return out.view(R, 1)
        return out
