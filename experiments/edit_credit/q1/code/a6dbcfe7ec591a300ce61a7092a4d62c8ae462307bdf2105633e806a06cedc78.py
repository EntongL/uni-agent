import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(x_ptr, out_ptr, L, Lp,
                       BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLK)
    xv = tl.load(x_ptr + pid * L + offs, mask=offs < L, other=0.0)
    xv = tl.maximum(xv, 0.0)
    tl.store(out_ptr + pid * Lp + offs + 2, xv, mask=offs < L)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        Lp = L + 4
        x = x.contiguous()
        out = torch.zeros((B, C, Lp), device=x.device, dtype=x.dtype)
        BLK = triton.next_power_of_2(L)
        _relu_pad1d_kernel[(B * C,)](x, out, L, Lp, BLK=BLK)
        return out
