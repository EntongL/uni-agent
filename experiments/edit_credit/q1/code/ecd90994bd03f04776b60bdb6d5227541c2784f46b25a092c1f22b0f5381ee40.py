import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(X, OUT,
                       L, OLC,
                       CPOW: tl.constexpr,
                       LBLK: tl.constexpr):
    pid = tl.program_id(0)
    r = pid // LBLK
    cb = pid % LBLK
    o0 = cb * LBLK
    offs_o = o0 + tl.arange(0, LBLK)
    offs_x = offs_o - 2
    offs_c = tl.arange(0, CPOW)
    c_mask = offs_c < CPOW
    xm = (offs_x >= 0) & (offs_x < L)
    xb = tl.load(X + r * L + offs_c[:, None] * 1 + offs_x[None, :],
                 mask=xm[None, :], other=0.0)
    val = tl.maximum(xb, 0.0)
    om = xm & (offs_o < OLC)
    tl.store(OUT + r * OLC + offs_c[:, None] * 1 + offs_o[None, :],
             val, mask=om[None, :] & c_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        OLC = L + 4
        out = x.new_zeros((B, C, OLC))
        CPOW = triton.next_power_of_2(C)
        X2 = x.view(B * C, L)
        O2 = out.view(B * C, OLC)
        LBLK = triton.next_power_of_2(OLC)
        nrow = B * C
        ncb = triton.cdiv(OLC, LBLK)
        grid = (nrow * ncb,)
        _relu_pad1d_kernel[(grid,)](
            X2, O2,
            L, OLC,
            CPOW=CPOW,
            LBLK=LBLK,
        )
        return out


def get_inputs():
    x = torch.randn(16, 3, 256)
    return [x]


def get_init_inputs():
    return [3]
