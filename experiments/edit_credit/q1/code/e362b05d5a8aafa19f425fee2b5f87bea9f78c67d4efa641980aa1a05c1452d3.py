import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(x_ptr, out_ptr,
                       B, C, L, Lp,
                       BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs_in = tl.arange(0, BLK)
    base = x_ptr + pid * L
    m_in = offs_in < L
    xv = tl.load(base + offs_in, mask=m_in, other=0.0)
    xv = tl.maximum(xv, 0.0)
    offs_out = offs_in + 2
    m_out = offs_out < Lp
    tl.store(out_ptr + pid * Lp + offs_out, xv, mask=m_out)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        Lp = L + 4
        x = x.contiguous()
        out = torch.empty((B, C, Lp), device=x.device, dtype=x.dtype)
        out[:, :, :2].fill_(0.0)
        out[:, :, Lp - 2:].fill_(0.0)
        total = B * C
        BLK = max(triton.next_power_of_2(L), 16)
        _relu_pad1d_kernel[(total,)](x, out, B, C, L, Lp, BLK=BLK)
        return out
