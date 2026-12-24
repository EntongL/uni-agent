import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(X, OUT,
                       L, OLC,
                       LBLK: tl.constexpr):
    pid = tl.program_id(0)
    oc = tl.program_id(1)
    o0 = pid * LBLK
    offs_o = o0 + tl.arange(0, LBLK)
    # source x column = i - 2 ; valid relu region 0 <= i-2 < L
    offs_x = offs_o - 2
    x_mask = (offs_x >= 0) & (offs_x < L)
    xb = tl.load(X + oc * L + offs_x, mask=x_mask, other=0.0)
    val = tl.maximum(xb, 0.0)
    o_mask = (offs_o < OLC) & (offs_x >= 0) & (offs_x < L)
    tl.store(OUT + oc * OLC + offs_o, val, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        OLC = L + 4
        out = x.new_zeros((B, C, OLC))
        LBLK = 128
        grid = (triton.cdiv(OLC, LBLK), B * C)
        _relu_pad1d_kernel[(grid,)](
            x, out,
            L, OLC,
            LBLK=LBLK,
        )
        return out


def get_inputs():
    x = torch.randn(16, 3, 256)
    return [x]


def get_init_inputs():
    return [3]
